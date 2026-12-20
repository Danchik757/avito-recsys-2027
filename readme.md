![Avito RecSys 2027](images/cover.png)

**NDCG@10 — 0,17091**

[Ответ](answer.csv) · [Полная выдача](answer_extra.csv)

## выбор

1. берем популярные объявления, историю покупателя и объявления, которые часто смотрят вместе с текущим
2. оставляем тот же регион и микрокатегорию, ремуваем текущее объявление и те, по которым покупатель уже писал продавцу
3. за основу берем выдачу catboost, для запросов в 3 категориях пересортировываем до 200 объявлений двумя моделями lightgbm

## проверка

делаем проверку, по каким объявлениям покупатель впервые написал продавцу за следующий день

| Срез | Запросы | NDCG@10 | Recall@100 |
|---|---:|---:|---:|
| Подбор | 6 112 | 0,1915 | 0,4532 |
| Контроль | 1 260 | 0,2154 | 0,4892 |

[CatBoost](src/base.py) · [LightGBM](src/train.py) · [Сравнение моделей](experiment.ipynb)

## Запуск


```bash
python -m pip install -r requirements.txt
python src/base.py
python src/prepare.py -216 -192 -168 -144 -60 0
python src/train.py
python src/predict.py work/models
python src/audit.py output
```

</details>
