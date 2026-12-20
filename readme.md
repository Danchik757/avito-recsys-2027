![Avito RecSys 2027](images/cover.png)

Итоговый результат на Stepik — **NDCG@10 0,17091**. Файл [answer.csv](answer.csv) содержит отправленные 31 038 запросов. В [answer_extra.csv](answer_extra.csv) находятся все 539 098 запросов, включая те же рекомендации в том же порядке.

## Воспроизведение

Для точного повторения сборки используйте обычный git clone с полной историей. Распакуйте [данные задания](https://disk.yandex.ru/d/YHEYBQ3mEMhQwg/public_dataset.zip) в public_dataset/ в корне проекта. Нужен Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ensemble/replay.py --out output
python src/audit.py --small output/answer.csv --extra output/answer_extra.csv
```

Сборка использует сохранённые предсказания ансамбля для 8 631 запроса и исходную выдачу CatBoost из коммита 51f010b. Она проверяет SHA-256 исходной выдачи и обоих результатов. Для получения только малого файла из полной выдачи без истории Git выполните `python src/extract.py`. Обе команды пишут малый файл в output/answer.csv.

## Модель

Опорная карточка задаёт микрокатегорию и регион. Из доступных объявлений исключаются сама карточка и прежние контакты покупателя. Поиск объединяет популярность, личную историю, совместные просмотры и соседей товаров. Для 8 631 запроса из requests.parquet в трёх микрокатегориях с большим числом размеченных запросов добавлены кандидаты и признаки. Две модели LightGBM LambdaRank сортируют до 200 объявлений. Оценки каждой модели приводятся к диапазону от 0 до 1 внутри запроса и складываются с весами 0,75 и 0,25. Для остальных 530 467 запросов полной выдачи сохранён исходный CatBoost.

В ensemble/runs лежат веса и параметры обеих моделей, в ensemble/weights — параметры смешивания. Код расчёта признаков и ранжирования находится в ensemble/. В src/ и model.cbm сохранён предыдущий вариант v3 с CatBoost QuerySoftMax для сравнения. Его отдельный запуск даёт другую выдачу.

## Проверка по времени

Обучение на срезах −216 и −192 часа, подбор на −168 и −144, контроль на −60. Для запроса в момент T учитываются события до T включительно. Метки — уникальные допустимые первые сообщения в следующие 24 часа. Исторический каталог восстановлен по последним известным событиям. Метрики ниже рассчитаны на запросах с метками в выбранных категориях.

| Срез | Запросы | NDCG@10 ансамбля | Recall@100 кандидатов |
|---|---:|---:|---:|
| Подбор | 6 112 | 0,191538 | 0,453246 |
| Контроль | 1 260 | 0,215425 | 0,489174 |

На контроле исходный CatBoost получил 0,196038, v3 получил 0,216094. Устойчивое преимущество над v3 на этом срезе не подтверждено. На Stepik v3 получил 0,16242.

## Применение в сервисе

По расписанию пересчитываем популярность, индекс соседей и статистику объявлений. Для покупателя храним последние просмотры, избранное и контакты. В момент запроса объединяем короткие списки, запрашиваем актуальные статусы и исключаем снятые объявления, опорную карточку и предыдущие контакты. Ранжируем до двухсот кандидатов, перед показом повторно проверяем доступность. При сбое модели используем исходный порядок объединённого списка.

Индексы и модель публикуем согласованными версиями с возможностью вернуть предыдущую. Следим за временем ответа на 95-м процентиле, частотой перехода к запасному списку, долями коротких выдач и неактивных карточек. В A/B-тесте делим покупателей на группы и сравниваем долю запросов с первым сообщением по рекомендованному объявлению за следующие сутки.

    2805224d572bb0f8a78fb6fa6db7b00cb194b24b3176113cb93877be5a9fba51  answer.csv
    3b7d7019385d6a4eaa790fb706c1eee4a2913011fa8640f787c177bb1250880b  answer_extra.csv

## Пересчёт ансамбля на Linux x86-64

Для пересчёта признаков нужен g++ с C++17. Следующие команды строят пул из исходных Parquet, применяют обе обученные модели и объединяют их результат с базовой выдачей. Для точного восстановления из сохранённых предсказаний достаточно команды replay выше.

```bash
python -m pip install -r ensemble/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONHASHSEED=42
mkdir -p work
git show 51f010b:answer_extra.csv > work/base.csv
python ensemble/build_base.py --data public_dataset --out work/base
python ensemble/server_export.py prepare --project . --data public_dataset --out work/production
python ensemble/retrieval.py --hours 0 --requests work/production/requests_0.parquet --data public_dataset --out work/production/retrieval_0.parquet
python ensemble/legacy_test_build.py --data public_dataset --cached work/base --reference-code ensemble/reference_code --out work/reference
python ensemble/augmented_test.py --data public_dataset --project . --production work/production --request-map work/base/request_ids.parquet --reference work/reference --out work/augmented
python ensemble/server_export.py score --data public_dataset --out work/results --run ensemble/weights --runs-root ensemble/runs --features-path work/augmented/augmented_0.parquet --request-map work/base/request_ids.parquet --threads 4 --batch-size 2000
python ensemble/server_export.py merge --data public_dataset --out work/results --scored work/results/scored_weights.csv --fallback work/base.csv
```
