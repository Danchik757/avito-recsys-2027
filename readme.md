![Avito RecSys 2027](images/cover.png)

**NDCG@10 — 0,17091**

**[Исходный код](src/)** · [Подготовка признаков](src/prepare.py) · [Обучение CatBoost](src/base.py) · [Обучение LightGBM](src/train.py) · [Сборка CSV](src/assemble.py)

[Ответ](answer.csv) · [Полная выдача](answer_extra.csv)

## Повтор результата 0,17091

Скачайте репозиторий через **Code → Download ZIP** и запустите из его корня. Нужен только Python 3.10 или новее.

```bash
python src/assemble.py
cmp output/answer.csv answer.csv
cmp output/answer_extra.csv answer_extra.csv
```

Команда собирает оба CSV из сохранённой выдачи CatBoost, прогнозов LightGBM и списка запросов в `models/`. Для сборки достаточно файлов GitHub. При совпадении `cmp` ничего не выводит.

## Решение

Берём популярные объявления, историю покупателя и совместные просмотры. Оставляем объявления из того же региона и микрокатегории. Исключаем текущую карточку и объявления, по которым покупатель уже писал продавцу. За основу берём выдачу CatBoost. Для 8 631 запроса две модели LightGBM пересортировывают до 200 кандидатов.

## Проверка

Оцениваем первые сообщения продавцам в течение суток после среза. В таблице учтены запросы с подходящими контактами в трёх микрокатегориях.

| Срез | Запросы | NDCG@10 | Recall@100 |
|---|---:|---:|---:|
| Подбор | 6 112 | 0,1915 | 0,4532 |
| Контроль | 1 260 | 0,2154 | 0,4892 |

## Пересчёт из исходных данных

Распакуйте [данные задания](https://disk.yandex.ru/d/YHEYBQ3mEMhQwg/public_dataset.zip) в `public_dataset/`. Нужны Python 3.12 и компилятор C++17 для Item2Vec. Запускайте команды из корня репозитория.

```bash
python -m pip install -r requirements.txt
python src/base.py
python src/prepare.py -216 -192 -168 -144 -60 0
python src/train.py
python src/predict.py work/models
python src/audit.py output
```

## Переобучение с исходным снимком признаков

Для результата на Stepik 0,17091 использован исходный снимок признаков LightGBM. В нём пять файлов `augmented_*.parquet`, четыре файла `labels_*.parquet` и таблица `ids.parquet`. Признаки и метки хранятся отдельно, их контрольные суммы записаны в [snapshot.json](models/snapshot.json).

Архив снимка доступен владельцу проекта на `vg-iai` в папке `~/recsys_20261220_2300/verify_0100/release/`. Для запуска нужны исходные данные в `public_dataset/` и установленный `requirements.txt`. Из чистой копии репозитория на сервере выполните

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONHASHSEED=42
snapshot_dir="$HOME/recsys_20261220_2300/verify_0100/release"
(cd "$snapshot_dir" && sha256sum -c avito-recsys-2027-snapshot.tar.sha256)
tar -xf "$snapshot_dir/avito-recsys-2027-snapshot.tar"
python src/prepare.py --snapshot original_features
python src/base.py
python src/train.py
python src/predict.py work/models
cmp output/answer.csv answer.csv
cmp output/answer_extra.csv answer_extra.csv
python src/audit.py output
```

Команды заново обучают CatBoost и обе LightGBM. CatBoost строится из истории, LightGBM — из сохранённых признаков и меток исходного эксперимента. На vg-iai с Python 3.12 обе модели LightGBM и оба итоговых CSV совпали с исходными побайтно. При построении признаков через `prepare.py` с временными срезами оценки похожести могут отличаться. На vg-iai такой пересчёт изменил 8 583 строки в каждом CSV.
