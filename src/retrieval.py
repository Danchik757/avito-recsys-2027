"""поиск похожих объявлений по категориям"""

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
    contacts = db.read_parquet(str(args.contacts)).df()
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
    if name in ('bm25', 'tfidf', 'cosine'):
        from implicit.nearest_neighbours import BM25Recommender, CosineRecommender, TFIDFRecommender
        if name == 'bm25':
            k1, b = args.bm25_k1, args.bm25_b
            model = BM25Recommender(K=k, K1=k1, B=b, num_threads=args.threads)
        elif name == 'tfidf':
            model = TFIDFRecommender(K=k, num_threads=args.threads)
        else:
            model = CosineRecommender(K=k, num_threads=args.threads)
        model.fit(R, show_progress=False)
        matrix = model.similarity
    elif name in ('rp3beta', 'p3alpha', 'userknn'):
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
        if name == 'rp3beta':
            alpha, beta = args.graph_alpha, args.graph_beta
            matrix = sim.rp3beta(binary.T.tocsr(), alpha=alpha, beta=beta, k=k, **opts)
        else:
            matrix = sim.p3alpha(binary.T.tocsr(), alpha=args.graph_alpha, k=k, **opts)
    elif name == 'ease':
        counts = np.asarray(binary.sum(axis=0)).ravel()
        keep = np.lexsort((np.arange(len(counts)), -counts))[:args.ease_limit]
        # память на шесть массивов и разреженную матрицу
        estimated_mib = len(keep) ** 2 * (6 * 8 + 8 + 4) / 2**20
        if estimated_mib > args.ease_memory_mib:
            raise ValueError(f"мало памяти для EASE: нужно {estimated_mib:.1f} МБ")
        if len(keep) < 2:
            return sparse.csr_matrix(Q.shape), None, perf_counter() - start, 0.0
        x = binary[:, keep]
        gram = (x.T @ x).toarray()
        inv = np.linalg.inv(gram + args.ease_l2 * np.eye(len(keep), dtype=np.float32))
        weights = -inv @ np.diag(1.0 / np.diag(inv))
        np.fill_diagonal(weights, 0)
        fit = perf_counter() - start
        return Q[:, keep] @ sparse.csr_matrix(weights.astype(float)), keep, fit, perf_counter() - start - fit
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
        totals = {model: {'fit_sec': 0.0, 'score_sec': 0.0, 'rows': 0, 'groups': 0} for model in DEFAULT_MODELS}
        for g, ((microcat, region), q) in enumerate(groups, 1):
            E = db.execute('''
                SELECT user_id, item_id, strength, age_hours FROM interactions
                WHERE microcat_id=? AND region_id=?
            ''', [int(microcat), int(region)]).df()
            if not len(E) or E.item_id.nunique() < 3:
                continue
            R, binary, Q, items, user_rows = encode_group(E, q)
            for name in DEFAULT_MODELS:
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


def retrieve(data, root, hour):
    args = argparse.Namespace(data=data, hours=hour, requests=root / f"requests_{hour}.parquet",
        contacts=root / f"contacts_{hour}.parquet", out=root / f"retrieval_{hour}.parquet",
        threads=2, memory="2GB", disk="2GB", lookback=168, top=80, neighbors=120,
        bm25_k1=1.2, bm25_b=.75, graph_alpha=.65, graph_beta=.35,
        ease_limit=1250, ease_memory_mib=128, ease_l2=120)
    run(args)
