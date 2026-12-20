import argparse
import ctypes
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from collect import write_parquet
from main import HOUR, connect


FACTORS = 64
# Лимиты на одну категорию защищают память обучения вне DuckDB.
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
                tokens.append(item)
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
    if cutoff == 0:
        db.execute("""
            CREATE OR REPLACE TEMP TABLE current_items AS
            SELECT item_id, region_id FROM catalog WHERE microcat_id = $1
        """, [category])
    else:
        db.execute("""
            CREATE OR REPLACE TEMP TABLE current_items AS
            WITH item_ids AS (SELECT DISTINCT item_id FROM interactions), metadata AS (
                SELECT item_id, arg_max(struct_pack(mc := microcat_id, rg := region_id),
                                struct_pack(t := event_time_offset_us, mc := microcat_id,
                                            rg := region_id, loc := location_id)) AS meta
                FROM history SEMI JOIN item_ids USING (item_id)
                WHERE event_time_offset_us <= $1 GROUP BY item_id
            )
            SELECT item_id, meta.rg AS region_id FROM metadata WHERE meta.mc = $2
        """, [cutoff, category])


def fit_als(db):
    from implicit.als import AlternatingLeastSquares
    from threadpoolctl import threadpool_limits

    pairs, num_users, num_items = db.execute("""
        SELECT count(*), count(DISTINCT user_id), count(DISTINCT item_id) FROM interactions
    """).fetchone()
    if pairs > MAX_PAIRS or num_users + num_items > MAX_FACTORS:
        raise MemoryError(f"Категория выходит за лимит: {pairs:,} пар, {num_users:,} пользователей, {num_items:,} объявлений")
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


def load_skipgram():
    source = Path(__file__).with_name("skipgram.cpp")
    system, architecture = platform.system(), platform.machine()
    if (system, architecture) == ("Darwin", "arm64"):
        library = source.with_suffix(".dylib")
        command = ["clang++", "-arch", "arm64", "-dynamiclib"]
    elif (system, architecture) == ("Linux", "x86_64"):
        library = source.with_suffix(".so")
        command = ["g++", "-march=native", "-shared", "-fPIC"]
    else:
        raise RuntimeError(f"Skip-gram поддерживает macOS arm64 и Linux x86_64, получено {system} {architecture}")
    if not library.is_file() or source.stat().st_mtime_ns > library.stat().st_mtime_ns:
        with TemporaryDirectory(dir=source.parent) as temporary:
            staged = Path(temporary) / library.name
            subprocess.run([*command, "-std=c++17", "-O3", str(source), "-o", str(staged)], check=True)
            staged.replace(library)
    native = ctypes.CDLL(str(library.resolve()))
    array = np.ctypeslib.ndpointer
    u32 = array(dtype=np.uint32, ndim=1, flags="C_CONTIGUOUS")
    u64 = array(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS")
    f32 = array(dtype=np.float32, flags="C_CONTIGUOUS")
    native.skipgram_alias.argtypes = [u64, ctypes.c_uint32, f32, u32]
    native.skipgram_alias.restype = None
    native.skipgram_train.argtypes = [
        u32, u32, ctypes.c_uint32, f32, f32, ctypes.c_uint32, f32, u32, u64,
        ctypes.c_uint64, ctypes.c_uint64,
    ]
    native.skipgram_train.restype = None
    return native


def sentence_batches(db, items):
    tokens = []
    offsets = [0]
    for sentence in Sentences(db):
        tokens.extend(sentence)
        offsets.append(len(tokens))
        if len(tokens) >= 65536:
            yield np.searchsorted(items, tokens).astype(np.uint32), np.asarray(offsets, dtype=np.uint32)
            tokens.clear()
            offsets[:] = [0]
    if tokens:
        yield np.searchsorted(items, tokens).astype(np.uint32), np.asarray(offsets, dtype=np.uint32)


def fit_i2v(db):
    data = db.execute("""
        SELECT item_id, count(*)::UBIGINT AS frequency
        FROM events WHERE event_type = 'view' GROUP BY item_id ORDER BY item_id
    """).fetchnumpy()
    items, counts = data["item_id"], data["frequency"]
    if not len(items):
        return None
    if len(items) > MAX_FACTORS:
        raise MemoryError(f"Словарь Item2Vec выходит за лимит: {len(items):,} объявлений")

    native = load_skipgram()
    probability = np.empty(len(items), dtype=np.float32)
    aliases = np.empty(len(items), dtype=np.uint32)
    native.skipgram_alias(counts, len(items), probability, aliases)
    seed = 42
    rng = np.random.default_rng(seed)
    inputs = rng.random((len(items), FACTORS), dtype=np.float32)
    inputs -= np.float32(0.5)
    inputs /= np.float32(FACTORS)
    outputs = np.zeros_like(inputs)
    state = np.array([seed], dtype=np.uint64)
    epochs = 3
    total = int(counts.sum()) * epochs
    processed = 0
    for _ in range(epochs):
        for encoded, boundaries in sentence_batches(db, items):
            native.skipgram_train(encoded, boundaries, len(boundaries) - 1, inputs, outputs, len(items),
                                  probability, aliases, state, processed, total)
            processed += len(encoded)
    if processed != total or not np.isfinite(inputs).all():
        raise RuntimeError("Некорректный результат обучения Item2Vec")
    return ItemVectors(items, inputs)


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


def top100(ids, scores, allowed):
    if scores is None:
        return np.empty(0, dtype=ids.dtype)
    valid = np.flatnonzero(allowed & np.isfinite(scores))
    if len(valid) > 100:
        threshold = np.partition(scores[valid], -100)[-100]
        above = valid[scores[valid] > threshold]
        tied = valid[scores[valid] == threshold]
        valid = np.r_[above, tied[:100 - len(above)]]
    return ids[valid[np.lexsort((ids[valid], -scores[valid]))]]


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
    scores_out, hits_out = [], []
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
                    for name, scores in (("als", als_scores), ("i2v", i2v_scores)):
                        hits_out.extend((rid, int(item), name) for item in top100(ids, scores, allowed))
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
                    if len(hits_out) >= 10000:
                        append_rows(db, "latent_hits", hits_out)
    append_rows(db, "latent_scores", scores_out)
    append_rows(db, "latent_hits", hits_out)


def diagnostics(db, labels_path):
    db.read_parquet(str(labels_path)).create_view("labels")
    rows = db.execute("""
        WITH selected_labels AS (
            SELECT l.* FROM labels l JOIN requests r USING (request_id)
            SEMI JOIN categories c USING (microcat_id)
        ), coverage AS (
            SELECT l.request_id, l.item_id, min(w.position) AS wider_position
            FROM selected_labels l LEFT JOIN wider w USING (request_id, item_id)
            GROUP BY l.request_id, l.item_id
        ), flags AS (
            SELECT c.*, count(h.source) FILTER (WHERE h.source = 'als') > 0 AS als,
                   count(h.source) FILTER (WHERE h.source = 'i2v') > 0 AS i2v
            FROM coverage c LEFT JOIN latent_hits h USING (request_id, item_id)
            GROUP BY ALL
        ), per_request AS (
            SELECT mode, request_id, count(*) AS n, count(*) FILTER (WHERE hit) AS hits,
                   count(*) FILTER (WHERE hit AND coalesce(wider_position > 100, true)) AS new100,
                   count(*) FILTER (WHERE hit AND coalesce(wider_position > 500, true)) AS new500
            FROM flags CROSS JOIN LATERAL
                (VALUES ('als', als), ('i2v', i2v), ('union', als OR i2v),
                        ('wider100', wider_position <= 100), ('wider500', wider_position <= 500)) AS modes(mode, hit)
            GROUP BY mode, request_id
        )
        SELECT mode, count(*), avg(hits / n), avg((hits > 0)::INT), sum(new100), sum(new500)
        FROM per_request GROUP BY mode ORDER BY mode
    """).fetchall()
    print("Источник · запросы · Recall · Hit · новые вне wider@100 / wider@500")
    for mode, count, recall, hit, new100, new500 in rows:
        novel = f" · {new100:,} / {new500:,}" if mode in ("als", "i2v", "union") else ""
        print(f"{mode} · {count:,} · {recall:.6f} · {hit:.6f}{novel}", flush=True)


def run(hours, data_dir, output_dir, join_wider):
    cutoff = hours * HOUR
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        with connect(data_dir, stage / "scratch") as db:
            db.execute("SET memory_limit = '1536MB'")
            db.execute("SET preserve_insertion_order = false")
            for name in ("requests", "contacts", "wider"):
                db.read_parquet(str(output_dir / f"{name}_{hours}.parquet")).create_view(name)
            db.execute("CREATE TABLE latent_scores(request_id BIGINT,item_id BIGINT,als_score FLOAT,i2v_score FLOAT)")
            db.execute("CREATE TABLE latent_hits(request_id BIGINT,item_id BIGINT,source VARCHAR)")
            select_categories(db, cutoff)
            categories = db.execute("SELECT * FROM categories ORDER BY events DESC, microcat_id").fetchall()
            for category, events in categories:
                print(f"Микрокатегория {category} · {events:,} событий", flush=True)
                prepare_category(db, category, cutoff)
                als = fit_als(db)
                vectors = fit_i2v(db)
                score_category(db, category, als, vectors)
                del als, vectors
            labels_path = output_dir / f"labels_{hours}.parquet"
            if labels_path.is_file():
                diagnostics(db, labels_path)
            features = stage / f"latent_{hours}.parquet"
            write_parquet(db, """
                SELECT w.request_id, w.item_id, s.als_score, s.i2v_score
                FROM wider w JOIN requests r USING (request_id)
                SEMI JOIN categories c USING (microcat_id)
                LEFT JOIN latent_scores s USING (request_id, item_id)
                ORDER BY request_id, item_id
            """, features)
            if join_wider:
                joined = stage / f"wider_latent_{hours}.parquet"
                write_parquet(db, """
                    SELECT w.*, s.als_score, s.i2v_score
                    FROM wider w LEFT JOIN latent_scores s USING (request_id, item_id)
                    ORDER BY request_id, position
                """, joined)
        features.replace(output_dir / features.name)
        if join_wider:
            joined.replace(output_dir / joined.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Пилот ALS и Item2Vec на трёх активных микрокатегориях")
    parser.add_argument("--hours", required=True, type=int)
    parser.add_argument("--data-dir", type=Path, default=Path("../public_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--join-wider", action="store_true")
    args = parser.parse_args()
    if args.hours > 0:
        parser.error("--hours должен быть не больше 0")
    run(args.hours, args.data_dir, args.output_dir, args.join_wider)
