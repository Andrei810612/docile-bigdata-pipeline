# DocILE Big Data Pipeline

**Проект по дисциплине «Автоматизация машинного обучения-2»**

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

_Заполняются после прогона: число строк OCR, метрики F1/accuracy классификатора,
precision/recall связывания, время этапов._
