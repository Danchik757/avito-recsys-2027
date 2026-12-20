#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONHASHSEED=42
mkdir -p work
git show 51f010b:answer_extra.csv > work/base.csv
python ensemble/build_base.py --data public_dataset --out work/base
python ensemble/export.py prepare --project . --data public_dataset --out work/production
python ensemble/retrieval.py --hours 0 --requests work/production/requests_0.parquet --data public_dataset --out work/production/retrieval_0.parquet
python ensemble/features.py --data public_dataset --cached work/base --out work/reference
python ensemble/pool.py --data public_dataset --project . --production work/production --request-map work/base/request_ids.parquet --reference work/reference --out work/augmented
python ensemble/export.py score --data public_dataset --out work/results --run ensemble/weights --runs-root ensemble/runs --features-path work/augmented/augmented_0.parquet --request-map work/base/request_ids.parquet --threads 4 --batch-size 2000
python ensemble/export.py merge --data public_dataset --out work/results --scored work/results/scored_weights.csv --fallback work/base.csv
