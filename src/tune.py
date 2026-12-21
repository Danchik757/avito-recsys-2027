import argparse
import csv
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna

from train import DEV, FEATURES, TRAIN, WORK, labeled, metrics, training_arrays

POOLS = (200, 300, 100, 500)
START = dict(learning_rate=.08, max_depth=5, n_estimators=190, reg_lambda=1.,
             min_child_samples=50, colsample_bytree=.99)


def tune(root, trials, seconds):
    training = [labeled(root, h, k=max(POOLS)) for h in TRAIN]
    dev = [labeled(root, h, k=max(POOLS)) for h in DEV]
    output = root / "tuning"
    output.mkdir(exist_ok=True, parents=True)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=40),
    )
    for k in POOLS:
        study.enqueue_trial(dict(k=k, hard=False, **START))

    def objective(trial):
        k = trial.suggest_categorical("k", POOLS)
        trial.suggest_categorical("hard", [False])
        params = dict(
            learning_rate=trial.suggest_float("learning_rate", .035, .14, log=True),
            max_depth=trial.suggest_int("max_depth", 4, 8),
            n_estimators=trial.suggest_int("n_estimators", 70, 220, step=30),
            reg_lambda=trial.suggest_float("reg_lambda", .1, 16., log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 35, 110, step=15),
            colsample_bytree=trial.suggest_float("colsample_bytree", .65, 1.),
        )
        x, y, groups = training_arrays(training, k)
        xv, yv, valid_groups = training_arrays(dev, k)

        def prune(env):
            step = env.iteration + 1
            if step % 20 == 0:
                value = next(value for _, label, value, _ in env.evaluation_result_list
                             if label.startswith("ndcg"))
                trial.report(value, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        model = lgb.LGBMRanker(
            objective="lambdarank", n_jobs=4, verbosity=-1, random_state=42,
            force_col_wise=True, lambdarank_truncation_level=13,
            num_leaves=min(2 ** params["max_depth"] - 1, 55), **params,
        )
        model.fit(x, y, group=groups, eval_set=[(xv, yv)], eval_group=[valid_groups],
                  eval_at=[10], callbacks=[lgb.early_stopping(18, verbose=False), prune])
        daily = []
        for rows, counts in dev:
            rows = rows[rows.pos <= k]
            scored = rows.assign(score=model.predict(rows[FEATURES].to_numpy()))
            ranked = scored.sort_values(["request_id", "score", "pos", "item_id"],
                                        ascending=[True, False, True, True])
            daily.append(metrics(ranked, counts).ndcg.to_numpy())
        score = float(np.concatenate(daily).mean())
        trial.set_user_attr("best_iteration", model.best_iteration_)
        trial.set_user_attr("daily_ndcg", [float(day.mean()) for day in daily])
        completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        if not completed or score > study.best_value:
            model.booster_.save_model(str(output / "best.txt"))
        return score

    study.optimize(objective, n_trials=trials, timeout=seconds, gc_after_trial=True)
    columns = ["trial", "status", "k", "hard", *START, "best_iteration",
               "ndcg_dev", "ndcg_minus168", "ndcg_minus144", "pruning_score"]
    with (output / "experiments.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        for trial in study.trials:
            row = dict(trial=trial.number, status=trial.state.name, **trial.params)
            if trial.state == optuna.trial.TrialState.COMPLETE:
                a, b = trial.user_attrs["daily_ndcg"]
                row.update(best_iteration=trial.user_attrs["best_iteration"],
                           ndcg_dev=trial.value, ndcg_minus168=a, ndcg_minus144=b)
            elif trial.state == optuna.trial.TrialState.PRUNED:
                row["pruning_score"] = trial.value
            writer.writerow(row)
    print(study.best_params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="подбор параметров LightGBM")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    tune(args.work, args.trials, args.seconds)
