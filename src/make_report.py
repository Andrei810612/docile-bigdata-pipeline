# -*- coding: utf-8 -*-
"""Генерация отчёта Word по итоговому проекту. Запуск: python src/make_report.py"""
import os
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "Отчёт_Пономарёв_Итоговый_проект.docx")
SHOTS = os.path.join(ROOT, "screenshots")

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)

def h(text, lvl=1):
    doc.add_heading(text, level=lvl)

def p(text, bold=False):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    return par

def bullets(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")

def img(name, caption, width=16):
    path = os.path.join(SHOTS, name)
    if os.path.exists(path):
        doc.add_picture(path, width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(10)

# ---- Титул ----
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Итоговый проект по дисциплине\n«Автоматизация машинного обучения-2»\n\n"
              "Распределённый пайплайн извлечения, структурирования и связывания\n"
              "данных документов DocILE (Spark, MLlib, ClickHouse, Object Storage)\n\n"
              "Выполнил: Пономарёв Андрей, группа РИМ-250922к\n2026 г.")
r.bold = True
r.font.size = Pt(16)
doc.add_page_break()

# ---- 1. Цель ----
h("1. Цель и постановка задачи")
p("Цель — построить сквозной пайплайн обработки большого датасета документов DocILE "
  "(Doc Information Localization and Extraction): от сырых OCR-JSON до аналитических "
  "витрин в колоночной СУБД ClickHouse и артефактов в объектном хранилище.")
bullets([
    "ETL: 25 680 документов (OCR JSON) → колоночное хранение Parquet (snappy, партиционирование);",
    "обучение модели классификации слов на поля документа (KILE) с подбором гиперпараметров;",
    "связывание документов между собой методом MinHashLSH с оценкой качества;",
    "загрузка витрин в ClickHouse и артефактов в Yandex Object Storage.",
])

# ---- 2. Датасет ----
h("2. Датасет")
p("DocILE — бенчмарк документов (счета, формы) с OCR-разметкой. Использованы:")
bullets([
    "annotated-trainval: 5 680 размеченных документов (train 5 180 + val 500) с извлечёнными "
    "полями (55 типов: номер счёта, дата, сумма, ИНН и т.д.) и cluster_id;",
    "unlabeled: 20 000 неразмеченных документов (только OCR); в метаданных есть cluster_id — "
    "использован как прокси-разметка для оценки связывания.",
])
p("Структура OCR: документ → страницы → блоки → строки → слова (текст + нормированные "
  "координаты bbox 0..1). Исходные JSON занимают ~4 ГБ.")

# ---- 3. Архитектура ----
h("3. Архитектура пайплайна")
p("OCR JSON (25 680 файлов) → [01_etl_ocr_to_parquet.py] → Parquet/snappy, "
  "партиции по subset → [02_train_classifier.py] → модель (TF-IDF + координаты → "
  "логистическая регрессия, CrossValidator) → [03_lsh_linking.py] → пары похожих "
  "документов (MinHashLSH) → [04_load_clickhouse.py] → витрины docile.doc_summary и "
  "docile.doc_links в ClickHouse → артефакты (модель, пары, витрины) → бакет "
  "Object Storage docile-ponomarev-andrey-artifacts.")

# ---- 4. Spark ----
h("4. Обработка на Apache Spark")
h("4.1. Типы файлов и схема", 2)
p("Источник — полуструктурированный JSON; витрина — Parquet (колоночный формат). "
  "Схема слова: docid STRING, page INT, x0..y1 DOUBLE, txt STRING, subset STRING, "
  "cluster_id INT (nullable).")
h("4.2. Сжатие и партиционирование", 2)
p("Parquet со сжатием snappy: 28 249 234 слова, 379 МБ (сжатие примерно в 10 раз "
  "относительно исходных JSON). Партиционирование по subset (train/val/unlabeled) — "
  "запросы по одному сплиту читают только свою папку (partition pruning).")
h("4.3. Кеширование", 2)
p("DataFrame слов кешируется (.cache()): первый count() занял 1,3 мин, повторный — "
  "0,2 с, данные читаются из памяти (InMemoryTableScan), стадия чтения Parquet "
  "пропускается (skipped).")
img("spark_jobs_etl.png", "Рис. 1. Список джоб ETL в Spark History Server")
img("dag_etl_job4_write.png", "Рис. 2. DAG записи Parquet: AQEShuffleRead → WriteFiles")
img("dag_etl_job4_cache_exchange.png", "Рис. 3. DAG повторного count(): InMemoryTableScan (кеш)")

# ---- 5. Модель ----
h("5. Модель классификации слов (KILE)")
p("Задача: отнести каждое слово документа к одному из 55 типов полей либо к фону "
  "(background). Разметка слов выполнена broadcast hash join координат слов с "
  "bbox полей (IoU > 0.3, выбор максимума через Window row_number) — без Python UDF.")
p("Признаки: TF-IDF по токенам слова (HashingTF 2^18 + IDF) + нормированные "
  "координаты bbox (VectorAssembler). Модель: логистическая регрессия; подбор "
  "гиперпараметров — CrossValidator (3 фолда) по F1.")
bullets([
    "обучающая выборка: 291 571 слово (фон сэмплирован 15% — борьба с дисбалансом классов);",
    "F1 = 0.8672, accuracy = 0.8803 на валидации;",
    "лучшие параметры: regParam = 0.01, elasticNetParam = 0.0 (L2);",
    "модель сохранена в artifacts/model/ (Spark ML Pipeline).",
])

# ---- 6. Связывание ----
h("6. Связывание документов (MinHashLSH)")
p("Для каждого документа строятся 3-шинглы текста, HashingTF (2^18) и MinHash-подписи "
  "(5 хеш-таблиц). approxSimilarityJoin находит пары с расстоянием Жаккара не выше "
  "порога без квадратичного перебора. Качество оценено по прокси-разметке cluster_id: "
  "пара верна, если cluster_id совпадают. Прогоны на выборке 10 000 документов "
  "(ограничение — свободное место на диске узла):")
tbl = doc.add_table(rows=4, cols=6)
tbl.style = "Light Grid Accent 1"
hdr = ["порог расстояния", "similarity ≥", "пар найдено", "верных", "precision", "recall"]
rows = [["0.3", "0.7", "34 198", "9 798", "0.2865", "0.0049"],
        ["0.5", "0.5", "100 615", "24 543", "0.2439", "0.0123"],
        ["0.7", "0.3", "127 863", "31 068", "0.2430", "0.0156"]]
for j, v in enumerate(hdr):
    tbl.rows[0].cells[j].text = v
for i, row in enumerate(rows, 1):
    for j, v in enumerate(row):
        tbl.rows[i].cells[j].text = v
p("")
p("Recall невысок: документы одного кластера — счета одного шаблона, но с разным "
  "содержимым, поэтому схожесть Жаккара полного текста редко превышает 0.5. Виден "
  "ожидаемый компромисс: снижение порога расстояния повышает precision, повышение — recall.")

# ---- 7. Хранение ----
h("7. Хранение данных: ClickHouse и Object Storage")
p("ClickHouse 24.8 поднят в Docker (single-node). Созданы таблицы движка MergeTree:")
bullets([
    "docile.doc_summary (docid, subset, cluster_id Nullable, max_page, n_words), "
    "ORDER BY (subset, cluster_id) — 25 639 документов;",
    "docile.doc_links (a, b, similarity, correct), ORDER BY (a, b) — 127 863 пары.",
])
img("clickhouse_doc_summary.png", "Рис. 4. Агрегация по сплитам в ClickHouse Play (0.012 с)")
img("clickhouse_doc_links.png", "Рис. 5. Статистика связей в ClickHouse Play")
p("Артефакты (модель, пары связей, витрина doc_summary) загружены в бакет "
  "Yandex Object Storage: docile-ponomarev-andrey-artifacts.")

# ---- 8. Выводы ----
h("8. Выводы")
bullets([
    "Колоночное хранение (Parquet + snappy) сжало данные ~в 10 раз; партиционирование "
    "по subset и кеширование дали интерактивную скорость повторных запросов;",
    "модель на TF-IDF + геометрии достигает F1 = 0.8672 на 56 классах;",
    "MinHashLSH связывает документы без полного перебора пар; порог расстояния "
    "управляет компромиссом precision/recall;",
    "ClickHouse отвечает на агрегирующие запросы по витринам за миллисекунды.",
])

# ---- 9. Ссылки ----
h("9. Ссылки")
bullets([
    "GitHub (код, README): https://github.com/Andrei810612/docile-bigdata-pipeline",
    "Бакет Object Storage: docile-ponomarev-andrey-artifacts (каталог ponomarev-andrey, "
    "облако urfu-ml-automation-2026)",
    "Проект DataSphere: ponomarev-andrey-docile-bigdata-pipeline (сообщество "
    "urfu-ml-automation): https://datasphere.yandex.cloud/communities/"
    "bt1t9eoomes31pn7ntr8/projects/bt1upvq6d11drbtltq9",
    "Папка на Яндекс.Диске: «Проект_РИМ-250922к» (ссылка добавляется перед сдачей)",
])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("OK:", OUT)
