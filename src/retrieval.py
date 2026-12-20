"""поиск похожих объявлений по категориям"""

from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse

HOUR = 3_600_000_000
DEFAULT_MODELS = ('bm25', 'tfidf', 'cosine', 'userknn', 'rp3beta', 'p3alpha', 'ease')


def load_slice(db, data, root, hour):
    cutoff = hour * HOUR
    db.read_parquet(str(data / 'history.parquet')).create_view('history')
    db.read_parquet(str(root / f"requests_{hour}.parquet")).create_view('requests')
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
    ''', [cutoff - 168 * HOUR, cutoff, HOUR])
    contacts = db.read_parquet(str(root / f"contacts_{hour}.parquet")).df()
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


def fit_scores(name, R, binary, Q, user_rows):
    k = min(121, R.shape[1])
    if name in ('bm25', 'tfidf', 'cosine'):
        from implicit.nearest_neighbours import BM25Recommender, CosineRecommender, TFIDFRecommender
        if name == 'bm25':
            model = BM25Recommender(K=k, K1=1.2, B=.75, num_threads=2)
        elif name == 'tfidf':
            model = TFIDFRecommender(K=k, num_threads=2)
        else:
            model = CosineRecommender(K=k, num_threads=2)
        model.fit(R, show_progress=False)
        matrix = model.similarity
    elif name in ('rp3beta', 'p3alpha', 'userknn'):
        import similaripy as sim
        opts = dict(verbose=False, format_output='csr', num_threads=2)
        if name == 'userknn':
            warm = np.flatnonzero(np.diff(Q.indptr))
            if not len(warm):
                return sparse.csr_matrix(Q.shape), None
            knn = sim.cosine(Q[warm], R.T.tocsr(), k=min(61, R.shape[0]), **opts).tocoo()
            rows = warm[knn.row]
            other_user = knn.col != user_rows[rows]
            similarity = sparse.csr_matrix((knn.data[other_user], (rows[other_user], knn.col[other_user])),
                                           shape=(Q.shape[0], R.shape[0]))
            similarity.eliminate_zeros()
            return similarity @ R, None
        opts['target_rows'] = np.unique(Q.indices)
        if not len(opts['target_rows']):
            return sparse.csr_matrix(Q.shape), None
        if name == 'rp3beta':
            matrix = sim.rp3beta(binary.T.tocsr(), alpha=.65, beta=.35, k=k, **opts)
        else:
            matrix = sim.p3alpha(binary.T.tocsr(), alpha=.65, k=k, **opts)
    elif name == 'ease':
        counts = np.asarray(binary.sum(axis=0)).ravel()
        keep = np.lexsort((np.arange(len(counts)), -counts))[:1250]
        if len(keep) < 2:
            return sparse.csr_matrix(Q.shape), None
        x = binary[:, keep]
        gram = (x.T @ x).toarray()
        inv = np.linalg.inv(gram + 120 * np.eye(len(keep), dtype=np.float32))
        weights = -inv @ np.diag(1.0 / np.diag(inv))
        np.fill_diagonal(weights, 0)
        return Q[:, keep] @ sparse.csr_matrix(weights.astype(float)), keep
    matrix = sparse.csr_matrix(matrix)
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    scores = Q @ matrix
    return scores, None


def rows_for_group(scores, keep, items, q, contacts, name, limit):
    local_items = items if keep is None else items[keep]
    q_ids = q.request_id.to_numpy()
    q_users = q.user_id.to_numpy()
    q_anchors = q.anchor_item_id.to_numpy()
    scores = sparse.csr_matrix(scores)
    def predictions():
        for i, (start, end) in enumerate(zip(scores.indptr[:-1], scores.indptr[1:])):
            yield i, local_items[scores.indices[start:end]], scores.data[start:end]
    request_chunks, item_chunks, score_chunks, rank_chunks = [], [], [], []
    for i, ids, values in predictions():
        valid = np.isfinite(values) & (ids != q_anchors[i])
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


def retrieve(data, root, hour):
    with TemporaryDirectory(dir=root) as tmp, duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='2GB'; SET max_temp_directory_size='2GB'")
        db.execute("SET temp_directory=?", [tmp])
        requests, contacts = load_slice(db, data, root, hour)
        db.execute("""
            CREATE TEMP TABLE candidates (
                request_id BIGINT, item_id BIGINT, source VARCHAR, score FLOAT, source_rank INTEGER
            )
        """)
        groups = requests.groupby(["microcat_id", "region_id"], sort=False)
        for (category, region), group in groups:
            events = db.execute("""
                SELECT user_id, item_id, strength, age_hours FROM interactions
                WHERE microcat_id=? AND region_id=?
            """, [int(category), int(region)]).df()
            if events.item_id.nunique() < 3:
                continue
            R, binary, Q, items, users = encode_group(events, group)
            for name in DEFAULT_MODELS:
                scores, selected = fit_scores(name, R, binary, Q, users)
                rows = rows_for_group(scores, selected, items, group, contacts, name, 80)
                if rows is not None:
                    db.register("candidate_rows", rows)
                    db.execute("INSERT INTO candidates SELECT * FROM candidate_rows")
                    db.unregister("candidate_rows")
        path = root / f"retrieval_{hour}.parquet"
        db.execute("COPY candidates TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(path)])
