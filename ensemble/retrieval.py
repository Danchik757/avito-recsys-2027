"""Temporal collaborative candidate generators, trained separately by category and region."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse

HOUR = 3_600_000_000
DEFAULT_MODELS = ('bm25', 'tfidf', 'cosine', 'userknn', 'rp3beta', 'p3alpha', 'ease')
BM25_VARIANTS = {'bm25_low': (0.8, 0.3), 'bm25_high': (1.8, 0.9)}
GRAPH_VARIANTS = {'rp3beta_light': (0.5, 0.15), 'rp3beta_strong': (0.8, 0.65)}
ALL_MODELS = (*DEFAULT_MODELS, 'bpr', 'lmf', *BM25_VARIANTS, *GRAPH_VARIANTS)


def load_slice(db, args):
    cutoff = args.hours * HOUR
    db.read_parquet(str(args.data / 'history.parquet')).create_view('history')
    db.read_parquet(str(args.requests)).create_view('requests')
    requests = db.execute('''
        SELECT request_id, user_id, anchor_item_id, microcat_id, region_id FROM requests
        WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL AND anchor_item_id IS NOT NULL
        ORDER BY request_id
    ''').df()
    db.execute('''
        CREATE TEMP TABLE interactions AS
        SELECT microcat_id, region_id, user_id, item_id,
               (1 + ln(1 + count(*) FILTER (WHERE event_type='view'))
                + 1.5 * (count(*) FILTER (WHERE event_type='favorite') > 0)::INT
                + 2.5 * (count(*) FILTER (WHERE event_type='first_text_message') > 0)::INT)::FLOAT AS strength,
               (($2 - max(event_time_offset_us)) / $3)::FLOAT AS age_hours
        FROM history
        SEMI JOIN (SELECT DISTINCT microcat_id, region_id FROM requests) USING (microcat_id, region_id)
        WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2
        GROUP BY microcat_id, region_id, user_id, item_id
        QUALIFY row_number() OVER (
            PARTITION BY microcat_id, region_id, user_id
            ORDER BY max(event_time_offset_us) DESC, item_id
        ) <= 100
        ORDER BY microcat_id, region_id, user_id, item_id
    ''', [cutoff - args.lookback * HOUR, cutoff, HOUR])
    if args.contacts is not None:
        contacts = db.execute('''
            SELECT DISTINCT user_id,item_id FROM read_parquet(?)
            SEMI JOIN (SELECT DISTINCT user_id FROM requests) USING (user_id)
        ''', [str(args.contacts)]).df()
    else:
        contacts = db.execute('''
            SELECT DISTINCT user_id, item_id FROM history
            SEMI JOIN (SELECT DISTINCT user_id FROM requests) USING (user_id)
            WHERE event_type='first_text_message' AND event_time_offset_us <= ?
        ''', [cutoff]).df()
    return requests, contacts.groupby('user_id', sort=False).item_id.agg(set).to_dict()


def encode_group(events, q):
    users, user_index = np.unique(events.user_id.to_numpy(), return_inverse=True)
    items, item_index = np.unique(events.item_id.to_numpy(), return_inverse=True)
    shape = (len(users), len(items))
    R = sparse.csr_matrix((events.strength.to_numpy(), (user_index, item_index)), shape=shape)
    binary = R.copy()
    binary.data.fill(1)
    ages = sparse.csr_matrix((events.age_hours.to_numpy(), (user_index, item_index)), shape=shape)
    user_rows = np.searchsorted(users, q.user_id.to_numpy())
    found = (user_rows < len(users)) & (users[np.minimum(user_rows, len(users) - 1)] == q.user_id)
    anchors = np.searchsorted(items, q.anchor_item_id.to_numpy())
    anchor_found = (anchors < len(items)) & (items[np.minimum(anchors, len(items) - 1)] == q.anchor_item_id)
    profiles = []
    for row, known_user, anchor, known_anchor in zip(user_rows, found, anchors, anchor_found):
        profile = {}
        if known_user:
            a, b = ages.indptr[row:row+2]
            order = np.argsort(ages.data[a:b], kind='stable')[:12]
            cols = ages.indices[a:b][order]
            age = ages.data[a:b][order]
            weights = np.exp2(-age / 24) * np.sqrt(R.data[a:b][order])
            profile.update(zip(cols, weights))
        if known_anchor:
            profile[int(anchor)] = 2.0
        profiles.append(profile)
    row_ids = np.repeat(np.arange(len(profiles)), [len(x) for x in profiles])
    indices = [col for profile in profiles for col in profile]
    data = [val for profile in profiles for val in profile.values()]
    Q = sparse.csr_matrix((np.asarray(data, dtype=np.float32), (row_ids, indices)), shape=(len(q), len(items)))
    return R, binary, Q, items, np.where(found, user_rows, -1)


def fit_scores(name, args, R, binary, Q, user_rows):
    start = perf_counter()
    k = min(args.neighbors + 1, R.shape[1])
    if name in ('bm25', 'tfidf', 'cosine', *BM25_VARIANTS):
        from implicit.nearest_neighbours import BM25Recommender, CosineRecommender, TFIDFRecommender
        if name == 'bm25' or name in BM25_VARIANTS:
            k1, b = BM25_VARIANTS.get(name, (args.bm25_k1, args.bm25_b))
            model = BM25Recommender(K=k, K1=k1, B=b, num_threads=args.threads)
        elif name == 'tfidf':
            model = TFIDFRecommender(K=k, num_threads=args.threads)
        else:
            model = CosineRecommender(K=k, num_threads=args.threads)
        model.fit(R, show_progress=False)
        matrix = model.similarity
    elif name in ('rp3beta', 'p3alpha', 'userknn', *GRAPH_VARIANTS):
        import similaripy as sim
        opts = dict(verbose=False, format_output='csr', num_threads=args.threads)
        if name == 'userknn':
            warm = np.flatnonzero(np.diff(Q.indptr))
            if not len(warm):
                return sparse.csr_matrix(Q.shape), None, perf_counter() - start, 0.0
            knn = sim.cosine(Q[warm], R.T.tocsr(), k=min(61, R.shape[0]), **opts).tocoo()
            rows = warm[knn.row]
            other_user = knn.col != user_rows[rows]
            similarity = sparse.csr_matrix((knn.data[other_user], (rows[other_user], knn.col[other_user])),
                                           shape=(Q.shape[0], R.shape[0]))
            similarity.eliminate_zeros()
            fit = perf_counter() - start
            return similarity @ R, None, fit, perf_counter() - start - fit
        opts['target_rows'] = np.unique(Q.indices)
        if not len(opts['target_rows']):
            return sparse.csr_matrix(Q.shape), None, perf_counter() - start, 0.0
        if name == 'rp3beta' or name in GRAPH_VARIANTS:
            alpha, beta = GRAPH_VARIANTS.get(name, (args.graph_alpha, args.graph_beta))
            matrix = sim.rp3beta(binary.T.tocsr(), alpha=alpha, beta=beta, k=k, **opts)
        else:
            matrix = sim.p3alpha(binary.T.tocsr(), alpha=args.graph_alpha, k=k, **opts)
    elif name == 'ease':
        from recpack.algorithms import EASE
        counts = np.asarray(binary.sum(axis=0)).ravel()
        keep = np.lexsort((np.arange(len(counts)), -counts))[:args.ease_limit]
        # Estimate 6 dense float64 work arrays plus the float64 CSR result and its int32 indices.
        estimated_mib = len(keep) ** 2 * (6 * 8 + 8 + 4) / 2**20
        if estimated_mib > args.ease_memory_mib:
            raise ValueError(f'EASE memory estimate {estimated_mib:.1f} MiB exceeds budget')
        if len(keep) < 2:
            return sparse.csr_matrix(Q.shape), None, perf_counter() - start, 0.0
        model = EASE(l2=args.ease_l2)
        model.fit(binary[:, keep])
        fit = perf_counter() - start
        return Q[:, keep] @ model.similarity_matrix_, keep, fit, perf_counter() - start - fit
    else:
        from implicit.bpr import BayesianPersonalizedRanking
        from implicit.lmf import LogisticMatrixFactorization
        settings = dict(factors=32, iterations=args.mf_iterations, num_threads=args.threads, random_state=41)
        if name == 'bpr':
            model = BayesianPersonalizedRanking(**settings, use_gpu=False)
        else:
            model = LogisticMatrixFactorization(**settings)
        model.fit(R, show_progress=False)
        fit = perf_counter() - start
        mask = user_rows >= 0
        rows = np.flatnonzero(mask)
        return (model, rows, user_rows[mask]), None, fit, 0.0
    matrix = sparse.csr_matrix(matrix)
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    fit = perf_counter() - start
    scores = Q @ matrix
    return scores, None, fit, perf_counter() - start - fit


def rows_for_group(scores, keep, items, q, contacts, name, limit):
    local_items = items if keep is None else items[keep]
    q_ids = q.request_id.to_numpy()
    q_users = q.user_id.to_numpy()
    q_anchors = q.anchor_item_id.to_numpy()
    if isinstance(scores, tuple):
        model, valid_rows, model_users = scores
        def predictions():
            for i, user in zip(valid_rows, model_users):
                yield i, local_items, model.item_factors @ model.user_factors[user]
    else:
        scores = sparse.csr_matrix(scores)
        def predictions():
            for i, (start, end) in enumerate(zip(scores.indptr[:-1], scores.indptr[1:])):
                yield i, local_items[scores.indices[start:end]], scores.data[start:end]
    request_chunks, item_chunks, score_chunks, rank_chunks = [], [], [], []
    allowed_nonpositive = name in ('bpr', 'lmf')
    for i, ids, values in predictions():
        valid = np.isfinite(values) & (ids != q_anchors[i])
        if not allowed_nonpositive:
            valid &= values > 0
        banned = contacts.get(q_users[i])
        if banned:
            valid &= ~np.isin(ids, list(banned))
        if not np.any(valid):
            continue
        ids, values = ids[valid], values[valid]
        order = np.lexsort((ids, -values))[:limit]
        request_chunks.append(np.full(len(order), q_ids[i], dtype=np.int64))
        item_chunks.append(ids[order].astype(np.int64))
        score_chunks.append(values[order].astype(np.float32))
        rank_chunks.append(np.arange(1, len(order) + 1, dtype=np.int32))
    if not item_chunks:
        return None
    return pd.DataFrame({
        'request_id': np.concatenate(request_chunks),
        'item_id': np.concatenate(item_chunks),
        'source': name,
        'score': np.concatenate(score_chunks),
        'source_rank': np.concatenate(rank_chunks),
    })


def run(args):
    started = perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scratch = args.out.parent / f'.retrieval-scratch-{args.hours}-{args.out.stem}'
    scratch.mkdir(exist_ok=True)
    with duckdb.connect() as db:
        db.execute(f'SET threads={args.threads}')
        db.execute('SET enable_progress_bar=false')
        db.execute('SET memory_limit=?', [args.memory])
        db.execute('SET max_temp_directory_size=?', [args.disk])
        db.execute('SET temp_directory=?', [str(scratch.resolve())])
        q_all, contacts = load_slice(db, args)
        groups = q_all.groupby(['microcat_id', 'region_id'], sort=False)
        db.execute('''CREATE TEMP TABLE candidates (
            request_id BIGINT, item_id BIGINT, source VARCHAR, score FLOAT, source_rank INTEGER
        )''')
        print(json.dumps({'hours': args.hours, 'load_sec': round(perf_counter()-started, 3),
                          'groups': groups.ngroups, 'requests': len(q_all)}), flush=True)
        totals = {model: {'fit_sec': 0.0, 'score_sec': 0.0, 'rows': 0, 'groups': 0} for model in args.models}
        for g, ((microcat, region), q) in enumerate(groups, 1):
            E = db.execute('''
                SELECT user_id, item_id, strength, age_hours FROM interactions
                WHERE microcat_id=? AND region_id=?
            ''', [int(microcat), int(region)]).df()
            if not len(E) or E.item_id.nunique() < 3:
                continue
            R, binary, Q, items, user_rows = encode_group(E, q)
            for name in args.models:
                scores, selected, fit, infer = fit_scores(name, args, R, binary, Q, user_rows)
                rank_started = perf_counter()
                rows = rows_for_group(scores, selected, items, q, contacts, name, args.top)
                if rows is not None:
                    db.register('candidate_rows', rows)
                    db.execute('INSERT INTO candidates SELECT * FROM candidate_rows')
                    db.unregister('candidate_rows')
                    totals[name]['rows'] += len(rows)
                totals[name]['fit_sec'] += fit
                totals[name]['score_sec'] += infer + perf_counter() - rank_started
                totals[name]['groups'] += 1
                del scores, rows
            if g == 1 or g % 20 == 0 or g == groups.ngroups:
                print(json.dumps({'hours': args.hours, 'group': g, 'groups': groups.ngroups,
                                  'wall_sec': round(perf_counter()-started, 3)}), flush=True)
                gc.collect()
        staged = args.out.with_suffix('.tmp.parquet')
        db.execute('COPY candidates TO ? (FORMAT PARQUET, COMPRESSION ZSTD)', [str(staged)])
        staged.replace(args.out)
        print(json.dumps({'hours': args.hours, 'wall_sec': round(perf_counter()-started, 3),
                          'models': totals, 'out': str(args.out)}), flush=True)
    scratch.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hours', type=int, required=True)
    parser.add_argument('--requests', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--contacts', type=Path, help='optional same-cutoff cache of all prior contacts')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=ALL_MODELS, default=DEFAULT_MODELS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--memory', default='1300MB')
    parser.add_argument('--disk', default='750MB')
    parser.add_argument('--lookback', type=int, default=168)
    parser.add_argument('--top', type=int, default=80)
    parser.add_argument('--neighbors', type=int, default=120)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--graph-alpha', type=float, default=0.65)
    parser.add_argument('--graph-beta', type=float, default=0.35)
    parser.add_argument('--ease-limit', type=int, default=1250)
    parser.add_argument('--ease-memory-mib', type=int, default=128)
    parser.add_argument('--ease-l2', type=float, default=120)
    parser.add_argument('--mf-iterations', type=int, default=8)
    args = parser.parse_args()
    if args.top < 1 or args.threads < 1 or args.neighbors < 1 or args.ease_limit < 2:
        parser.error('Invalid retrieval limits')
    run(args)


if __name__ == '__main__':
    main()
