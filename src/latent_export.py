"""Обучение факторов v3 один раз, скоринг готовых кандидатов по батчам."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from latent import FACTORS, append_rows, fit_als, fit_i2v, positions, prepare_category, profiles, select_categories


@dataclass
class Factors:
    users: np.ndarray
    items: np.ndarray
    user_vectors: np.ndarray
    item_vectors: np.ndarray

    def scores(self, user_id, items):
        result = np.full(len(items), np.nan, dtype=np.float32)
        if not len(self.users) or not len(self.items):
            return result
        user_index = np.searchsorted(self.users, user_id)
        if user_index == len(self.users) or self.users[user_index] != user_id:
            return result
        indices, known = positions(self.items, items)
        if known.any():
            result[known] = self.item_vectors[indices[known]] @ self.user_vectors[user_index]
        return result

    @property
    def nbytes(self):
        return sum(array.nbytes for array in (self.users, self.items, self.user_vectors, self.item_vectors))


@dataclass
class Category:
    items: np.ndarray
    regions: np.ndarray
    als: Factors | None
    i2v: Factors | None


def _als_projection(model, request_users, candidate_items):
    if model is None:
        return None
    users, items, user_vectors, item_vectors = model
    user_idx, user_known = positions(users, request_users)
    item_idx, item_known = positions(items, candidate_items)
    return Factors(request_users[user_known], candidate_items[item_known],
                   user_vectors[user_idx[user_known]], item_vectors[item_idx[item_known]])


def _i2v_projection(db, category, vectors, candidate_items):
    if vectors is None:
        return None
    interests = profiles(db, category, vectors)
    user_ids = np.array(sorted(interests), dtype=np.int64)
    user_vectors = np.empty((len(user_ids), FACTORS), dtype=np.float32)
    for index, user in enumerate(user_ids):
        user_vectors[index] = interests.pop(int(user))
    item_idx, item_known = positions(vectors.items, candidate_items)
    selected = item_idx[item_known]
    item_vectors = vectors.vectors[selected]
    item_vectors /= vectors.norms[selected, None]
    return Factors(user_ids, candidate_items[item_known], user_vectors, item_vectors)


def prepare(db, cutoff=0):
    """Требует полный requests и представления history, catalog; держит проекции в RAM."""
    db.execute("""
        CREATE OR REPLACE TEMP TABLE latent_export_requests AS
        SELECT request_id, user_id, anchor_item_id, microcat_id, region_id FROM requests
    """)
    select_categories(db, cutoff)
    categories = db.execute("SELECT microcat_id FROM categories ORDER BY events DESC, microcat_id").fetchall()
    state = {}
    memory_limit = db.execute("SELECT current_setting('memory_limit')").fetchone()[0]
    db.execute("SET memory_limit = '1536MB'")
    try:
        for (category,) in categories:
            started = perf_counter()
            users = db.execute("""
                SELECT DISTINCT user_id FROM latent_export_requests
                WHERE microcat_id = ? AND region_id IS NOT NULL AND user_id IS NOT NULL ORDER BY user_id
            """, [category]).fetchnumpy()["user_id"]
            if not len(users):
                continue
            prepare_category(db, category, cutoff)
            active = db.execute("""
                SELECT item_id, region_id FROM current_items i
                SEMI JOIN (SELECT DISTINCT region_id FROM latent_export_requests WHERE microcat_id = ?) r
                USING (region_id) ORDER BY item_id
            """, [category]).fetchnumpy()
            als = _als_projection(fit_als(db), users, active["item_id"])
            i2v = _i2v_projection(db, category, fit_i2v(db), active["item_id"])
            state[category] = Category(active["item_id"], active["region_id"], als, i2v)
            projected = sum(model.nbytes for model in (als, i2v) if model is not None)
            print(f"Латентные факторы · {category} · {projected / 2**20:.1f} МиБ · {perf_counter() - started:.1f} с",
                  flush=True)
            for name in ("events", "interactions", "current_items"):
                db.execute(f"DROP TABLE {name}")
    finally:
        db.execute("SET memory_limit = ?", [memory_limit])
        db.execute("DROP TABLE categories")
    return state


def _identifier(name):
    if not name or not name.isidentifier():
        raise ValueError(f"Недопустимое имя временной таблицы: {name!r}")
    return '"' + name + '"'


def score(db, state, candidates="pool", output="latent_scores"):
    """Создаёт временную таблицу с одним рядом на (request_id, item_id)."""
    source, destination = _identifier(candidates), _identifier(output)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE latent_export_batch_values (
            request_id BIGINT, item_id BIGINT, als_score FLOAT, i2v_score FLOAT
        )
    """)
    with threadpool_limits(limits=1, user_api="blas"):
        for category, factors in state.items():
            if not len(factors.items):
                continue
            queries = db.execute(f"""
                WITH unseen AS (
                    SELECT DISTINCT c.request_id, c.item_id, r.user_id, r.region_id
                    FROM {source} c JOIN latent_export_requests r USING (request_id)
                    ANTI JOIN contacts p ON p.user_id = r.user_id AND p.item_id = c.item_id
                    WHERE r.microcat_id = ? AND r.region_id IS NOT NULL AND c.item_id <> r.anchor_item_id
                )
                SELECT request_id, user_id, region_id, list(item_id ORDER BY item_id)
                FROM unseen GROUP BY request_id, user_id, region_id
            """, [category]).fetchall()
            batch = []
            for request, user, region, ids in queries:
                idx, known = positions(factors.items, ids)
                active = known & (factors.regions[idx] == region)
                if not active.any():
                    continue
                items = np.asarray(ids)[active]
                als = factors.als.scores(user, items) if factors.als is not None else np.full(len(items), np.nan)
                i2v = factors.i2v.scores(user, items) if factors.i2v is not None else np.full(len(items), np.nan)
                for item, a, v in zip(items, als, i2v):
                    if np.isfinite(a) or np.isfinite(v):
                        batch.append((request, int(item), float(a) if np.isfinite(a) else None,
                                      float(v) if np.isfinite(v) else None))
                if len(batch) >= 10000:
                    append_rows(db, "latent_export_batch_values", batch)
            append_rows(db, "latent_export_batch_values", batch)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE {destination} AS
        SELECT c.request_id, c.item_id, s.als_score, s.i2v_score
        FROM (SELECT DISTINCT request_id, item_id FROM {source}) c
        LEFT JOIN latent_export_batch_values s USING (request_id, item_id)
    """)
    db.execute("DROP TABLE latent_export_batch_values")
