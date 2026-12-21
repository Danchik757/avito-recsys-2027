from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from main import HOUR, connect, write_parquet


FACTORS = 64
# лимиты на категорию
MAX_PAIRS = 12_000_000
MAX_FACTORS = 1_500_000


class Sentences:
    def __init__(self, db):
        self.db = db

    def __iter__(self):
        cursor = self.db.execute("""
            SELECT user_id, item_id FROM events WHERE event_type = 'view'
            ORDER BY user_id, event_time_offset_us, item_id
        """)
        user = None
        tokens = []
        while rows := cursor.fetchmany(8192):
            for next_user, item in rows:
                if len(tokens) == 4096 or next_user != user:
                    if tokens:
                        yield tokens
                    tokens = []
                user = next_user
                tokens.append(str(item))
        if tokens:
            yield tokens


def select_categories(db, cutoff):
    db.execute("""
        CREATE TEMP TABLE categories AS
        SELECT microcat_id, count(*) AS events FROM history
        WHERE event_time_offset_us BETWEEN $1 AND $2 AND microcat_id IS NOT NULL
        GROUP BY microcat_id ORDER BY events DESC, microcat_id LIMIT 3
    """, [cutoff - 168 * HOUR, cutoff])


def prepare_category(db, category, cutoff):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE events AS
        SELECT user_id, item_id, event_type, event_time_offset_us FROM history
        WHERE microcat_id = $1 AND event_time_offset_us BETWEEN $2 AND $3
          AND event_type IN ('view', 'favorite', 'first_text_message')
          AND user_id IS NOT NULL AND item_id IS NOT NULL
    """, [category, cutoff - 168 * HOUR, cutoff])
    db.execute("""
        CREATE OR REPLACE TEMP TABLE interactions AS
        SELECT user_id, item_id,
               sum(CASE event_type WHEN 'first_text_message' THEN 10 WHEN 'favorite' THEN 5 ELSE 1 END)::FLOAT AS weight
        FROM events GROUP BY user_id, item_id
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE current_items AS
        SELECT item_id, region_id FROM items WHERE microcat_id = $1
    """, [category])


def fit_als(db):
    from implicit.als import AlternatingLeastSquares
    from threadpoolctl import threadpool_limits

    pairs, num_users, num_items = db.execute("""
        SELECT count(*), count(DISTINCT user_id), count(DISTINCT item_id) FROM interactions
    """).fetchone()
    if pairs > MAX_PAIRS or num_users + num_items > MAX_FACTORS:
        raise MemoryError(f"лимит категории: {pairs:,} пар, {num_users:,} пользователей, {num_items:,} объявлений")
    if pairs == 0:
        return None
    rows = db.execute("SELECT * FROM interactions ORDER BY user_id, item_id").fetchnumpy()
    users, offsets = np.unique(rows["user_id"], return_index=True)
    items = np.unique(rows["item_id"])
    matrix = csr_matrix(
        (rows["weight"], np.searchsorted(items, rows["item_id"]).astype(np.int32), np.r_[offsets, pairs]),
        shape=(len(users), len(items)),
    )
    del rows
    model = AlternatingLeastSquares(
        factors=FACTORS, iterations=8, num_threads=3, use_gpu=False, random_state=42,
    )
    with threadpool_limits(limits=1, user_api="blas"):
        model.fit(matrix, show_progress=False)
    return users, items, model.user_factors, model.item_factors


class ItemVectors:
    def __init__(self, items, vectors):
        self.items = items
        self.vectors = vectors
        self.norms = np.linalg.norm(vectors, axis=1)
        self.norms[self.norms == 0] = 1


def fit_i2v(db):
    from gensim.models import Word2Vec

    size = db.execute("SELECT count(DISTINCT item_id) FROM events WHERE event_type = 'view'").fetchone()[0]
    if not size:
        return None
    if size > MAX_FACTORS:
        raise MemoryError(f"слишком большой словарь: {size:,}")

    model = Word2Vec(sentences=Sentences(db), sg=1, vector_size=FACTORS,
                     window=10, min_count=1, negative=5, sample=0,
                     seed=42, workers=1, epochs=3)
    items = np.asarray(model.wv.index_to_key, dtype=np.int64)
    order = np.argsort(items)
    return ItemVectors(items[order], model.wv.vectors[order])


def profiles(db, category, vectors):
    if vectors is None:
        return {}
    cursor = db.execute("""
        SELECT i.user_id, i.item_id, i.weight
        FROM interactions i SEMI JOIN (SELECT user_id FROM requests WHERE microcat_id = $1) r USING (user_id)
        ORDER BY i.user_id, i.item_id
    """, [category])
    result = {}
    while rows := cursor.fetchmany(8192):
        item_ids = [item for _, item, _ in rows]
        indices, known = positions(vectors.items, item_ids)
        for (user, _, weight), idx, found in zip(rows, indices, known):
            if found:
                if user not in result:
                    result[user] = np.zeros(FACTORS, dtype=np.float32)
                result[user] += weight * vectors.vectors[idx]
    for vector in result.values():
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
    return result


def positions(ids, values):
    slots = np.searchsorted(ids, values)
    np.minimum(slots, len(ids) - 1, out=slots)
    return slots, ids[slots] == values


def append_rows(db, table, rows):
    if rows:
        import pandas as pd

        frame = pd.DataFrame.from_records(rows)
        db.register("latent_batch", frame)
        db.execute(f"INSERT INTO {table} SELECT * FROM latent_batch")
        db.unregister("latent_batch")
        rows.clear()


def score_category(db, category, als, vectors):
    from threadpoolctl import threadpool_limits

    interests = profiles(db, category, vectors)
    regions = db.execute("SELECT DISTINCT region_id FROM requests WHERE microcat_id = ? ORDER BY region_id",
                         [category]).fetchall()
    scores_out = []
    for (region,) in regions:
        if region is None:
            continue
        ids = db.execute("SELECT item_id FROM current_items WHERE region_id = ? ORDER BY item_id",
                         [region]).fetchnumpy()["item_id"]
        if not len(ids):
            continue
        if als is not None:
            users, items, user_factors, item_factors = als
            idx, als_valid = positions(items, ids)
            als_matrix = item_factors[idx]
        if vectors is not None:
            i2v_indices, i2v_valid = positions(vectors.items, ids)
            i2v_matrix = vectors.vectors[i2v_indices] / vectors.norms[i2v_indices, None]
        db.execute("""
            CREATE OR REPLACE TEMP TABLE region_requests AS
            SELECT request_id, user_id, anchor_item_id FROM requests WHERE microcat_id = $1 AND region_id = $2
        """, [category, region])
        anchors = db.execute("SELECT request_id, user_id, anchor_item_id FROM region_requests ORDER BY request_id").fetchall()
        for offset in range(0, len(anchors), 1000):
            batch = anchors[offset:offset + 1000]
            first, last = batch[0][0], batch[-1][0]
            wider = db.execute("""
                SELECT w.request_id, list(w.item_id ORDER BY w.item_id)
                FROM wider w SEMI JOIN (SELECT request_id FROM region_requests WHERE request_id BETWEEN $1 AND $2) r USING (request_id)
                GROUP BY w.request_id
            """, [first, last]).fetchall()
            contact_rows = db.execute("""
                SELECT c.user_id, list(c.item_id)
                FROM contacts c SEMI JOIN (SELECT user_id FROM region_requests WHERE request_id BETWEEN $2 AND $3) r USING (user_id)
                SEMI JOIN (SELECT item_id FROM current_items WHERE region_id = $1) i USING (item_id)
                GROUP BY c.user_id
            """, [region, first, last]).fetchall()
            wider_by_request = dict(wider)
            contacts_by_user = dict(contact_rows)
            del wider, contact_rows
            with threadpool_limits(limits=1, user_api="blas"):
                for rid, user, anchor in batch:
                    allowed = ids != anchor
                    past = contacts_by_user.get(user)
                    if past:
                        contact_idx, known = positions(ids, past)
                        allowed[contact_idx[known]] = False
                    als_scores = i2v_scores = None
                    if als is not None:
                        u = np.searchsorted(users, user)
                        if u < len(users) and users[u] == user:
                            als_scores = als_matrix @ user_factors[u]
                            als_scores[~als_valid] = np.nan
                    if vectors is not None and user in interests:
                        i2v_scores = i2v_matrix @ interests[user]
                        i2v_scores[~i2v_valid] = np.nan
                    wider_items = wider_by_request.get(rid, ())
                    if wider_items:
                        wider_idx, known = positions(ids, wider_items)
                        for item, k, is_known in zip(wider_items, wider_idx, known):
                            if not is_known or not allowed[k]:
                                continue
                            a = float(als_scores[k]) if als_scores is not None and np.isfinite(als_scores[k]) else None
                            v = float(i2v_scores[k]) if i2v_scores is not None and np.isfinite(i2v_scores[k]) else None
                            if a is not None or v is not None:
                                scores_out.append((rid, item, a, v))
                    if len(scores_out) >= 10000:
                        append_rows(db, "latent_scores", scores_out)
    append_rows(db, "latent_scores", scores_out)


def run(hours, data_dir, output_dir):
    cutoff = hours * HOUR
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        with connect(data_dir, stage / "scratch") as db:
            db.execute("SET memory_limit = '1536MB'")
            db.execute("SET preserve_insertion_order = false")
            for name in ("items", "requests", "contacts", "wider"):
                db.read_parquet(str(output_dir / f"{name}_{hours}.parquet")).create_view(name)
            db.execute("CREATE TABLE latent_scores(request_id BIGINT,item_id BIGINT,als_score FLOAT,i2v_score FLOAT)")
            select_categories(db, cutoff)
            categories = db.execute("""
                SELECT * FROM categories SEMI JOIN requests USING (microcat_id)
                ORDER BY events DESC, microcat_id
            """).fetchall()
            for category, events in categories:
                print(f"Микрокатегория {category} · {events:,} событий", flush=True)
                prepare_category(db, category, cutoff)
                als = fit_als(db)
                vectors = fit_i2v(db)
                score_category(db, category, als, vectors)
                del als, vectors
            joined = stage / f"wider_latent_{hours}.parquet"
            write_parquet(db, """
                SELECT w.*, s.als_score, s.i2v_score
                FROM wider w LEFT JOIN latent_scores s USING (request_id, item_id)
                ORDER BY request_id, position
            """, joined)
        joined.replace(output_dir / joined.name)
