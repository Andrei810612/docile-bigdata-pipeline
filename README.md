# DocILE Big Data Pipeline

**Проект по дисциплине «Автоматизация машинного обучения-2»**

Выполнил: Пономарёв Андрей, группа РИМ-250922к

Проект в DataSphere: `ponomarev-andrey-docile-bigdata-pipeline`
(сообщество urfu-ml-automation, ноутбук `datasphere/DocILE_pipeline_Ponomarev.ipynb`)
https://datasphere.yandex.cloud/communities/bt1t9eoomes31pn7ntr8/projects/bt1upvq6d11drbtltq9

Бакет Object Storage: `docile-ponomarev-andrey-artifacts` (каталог
`ponomarev-andrey`, облако `urfu-ml-automation-2026`)

Отчёт и презентация: папка «Проект_РИМ-250922к» на Яндекс.Диске —
https://disk.yandex.ru/d/p3_SooWCjZMQMA

Тема: распределённый пайплайн извлечения, структурирования и связывания данных
деловых документов (датасет DocILE, Apache Spark `local[*]`, ClickHouse).

## Бизнес-задача

Автоматизация сверки первичных документов (счета, накладные, акты): из OCR-слова
документа нужно (1) классифицировать, к какому полю KILE оно относится
(номер счёта, дата, сумма, ИНН и т.д. — 55 классов), и (2) связать документы,
относящиеся к одной сделке, по текстовому сходству.

## Данные

[DocILE](https://docile.rossum.ai/) (Šimsa et al., ICDAR 2023) — крупнейший открытый
набор деловых документов: 6 680 размеченных документов (train/val) и ~932 тыс.
неразмеченных. Используются предрасчитанный OCR (DocTR), `annotations.json`
(разметка полей KILE с bbox) и `dataset.json` (cluster_id — идентификаторы
кластеров документов с одинаковым макетом). Доступ к данным — по токену
через форму на сайте датасета; в проекте использованы `annotated-trainval`
и OCR-only чанки `unlabeled` (без PDF).

## Почему Spark и ClickHouse

- **Apache Spark (local[*], один вычислительный узел)**: OCR-слова ~1 млн документов
  — это десятки миллионов JSON-записей; Spark даёт параллельный ETL на всех ядрах,
  схему-on-write (типизированный Parquet + snappy), партиционирование по поднабору
  и кеширование промежуточных DataFrame. DAG и план запроса видны в Spark UI.
- **ClickHouse (single-node, Docker)**: колоночная СУБД с движком MergeTree —
  подходит для аналитических витрин (агрегации по документам и связям) и
  масштабируется до кластера без смены модели данных.

## Архитектура (один узел)

```
DocILE JSON (OCR + annotations)
        │  00_inspect.py (диагностика схемы)
        ▼
Spark local[*] ETL ──► Parquet/snappy, partitionBy(subset)   [data/parquet]
        │  02_train_classifier.py: IoU-разметка слов → TF-IDF+геопризнаки
        │  → LogisticRegression MLlib + CrossValidator
        ▼
Модель + метрики ──► artifacts/  ──► Object Storage (бакет)
        │  03_lsh_linking.py: MinHashLSH (3-шинглы) → пары документов
        ▼
doc_summary + doc_links ──► ClickHouse (MergeTree)  [04_load_clickhouse.py]
```

## Запуск

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows
docker compose -p docile -f docker-compose.clickhouse.yml up -d
./download_dataset.sh TOKEN annotated-trainval data/docile --unzip      # токен с docile.rossum.ai
python src/00_inspect.py            # 1) проверить структуру JSON
python src/01_etl_ocr_to_parquet.py # 2) ETL: JSON -> parquet (Spark UI: localhost:4040)
python src/02_train_classifier.py   # 3) классификация полей KILE + подбор гиперпараметров
python src/03_lsh_linking.py        # 4) связывание документов (MinHashLSH)
python src/04_load_clickhouse.py    # 5) витрины в ClickHouse
```

Переменные окружения: `DOCILE_DIR`, `PARQUET_DIR`, `SPARK_DRIVER_MEMORY`,
`MAX_DOCS`, `LINK_MAX_DOCS`, `JACCARD`.

Требования: Java 17 (JAVA_HOME/SPARK_HOME на Windows с кириллическим путём
выставляются автоматически в `src/config.py` через 8.3-имена), Docker Desktop.

Задача связывания построена на `cluster_id` как прокси-разметке (не официальный
трек бенчмарка).

## Результаты

- **ETL**: 25 680 документов → **28 249 234 OCR-слова**, Parquet/snappy 379 МБ,
  партиции `subset=train/val/unlabeled`; время прогона ~30 мин (парсинг JSON в драйвере),
  джобы и DAG — в Spark History Server (скриншоты в `screenshots/`)
- **Классификация полей KILE** (56 классов: 55 полей + background):
  обучающая выборка 291 571 слово после downsampling background (15%);
  **F1 = 0.8672, accuracy = 0.8803**; лучшие гиперпараметры CrossValidator:
  `regParam=0.01`, `elasticNetParam=0.0` (L2); время ~17 мин
- **Связывание документов** (MinHashLSH, 3-шинглы, 5 хеш-таблиц, выборка
  10 000 документов — ограничение свободного места на диске узла).
  Важно: параметр `threshold` в `approxSimilarityJoin` — это **расстояние**
  Жаккара (т.е. similarity = 1 − threshold), поэтому рост порога расширяет
  поиск. Кривая качества (оценка по прокси-разметке `cluster_id`):

  | порог расстояния | similarity ≥ | пар найдено | верных | precision | recall |
  |---|---|---|---|---|---|
  | 0.3 | 0.7 | 34 198 | 9 798 | 0.2865 | 0.0049 |
  | 0.5 | 0.5 | 100 615 | 24 543 | 0.2439 | 0.0123 |
  | 0.7 | 0.3 | 127 863 | 31 068 | 0.2430 | 0.0156 |

  Recall низкий, т.к. документы одного кластера — это счета одного шаблона,
  но с разным содержимым: Жаккар полного текста редко ≥ 0.5. Витрины
  `doc_summary` (25 639 документов) и `doc_links` (127 863 пары) загружены
  в ClickHouse и в бакет Object Storage.
- Разметка слов метками полей реализована **broadcast hash join + IoU > 0.3**
  (без Python UDF — устойчивее и быстрее на Windows-узле)
