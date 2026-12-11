# -*- coding: utf-8 -*-
"""Презентация итогового проекта (7 слайдов). Запуск: python src/make_presentation.py"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "Презентация_Пономарёв_Итоговый_проект.pptx")
SHOTS = os.path.join(ROOT, "screenshots")

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def slide(title, lines=None, img=None, img_w=8.5):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.4), Inches(0.3), Inches(12.5), Inches(1))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(32); p.font.bold = True
    y = 1.3
    if lines:
        body = s.shapes.add_textbox(Inches(0.5), Inches(y), Inches(12.3), Inches(5.5))
        tf = body.text_frame
        tf.word_wrap = True
        for i, ln in enumerate(lines):
            par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            par.text = ln
            par.font.size = Pt(20)
            par.space_after = Pt(8)
        y += 0.55 * len(lines) + 0.3
    if img:
        path = os.path.join(SHOTS, img)
        if os.path.exists(path):
            pic = s.shapes.add_picture(path, Inches(0.5), Inches(y), width=Inches(img_w))
            if pic.top + pic.height > Inches(7.3):
                k = (Inches(7.3) - Inches(y)) / pic.height
                pic.width = int(pic.width * k); pic.height = int(pic.height * k)

slide("Итоговый проект: Big Data пайплайн на DocILE",
      ["Пономарёв Андрей, группа РИМ-250922к, 2026",
       "Дисциплина «Автоматизация машинного обучения-2»",
       "",
       "Spark · MLlib · ClickHouse · Yandex Object Storage · DataSphere"])

slide("Задача и данные",
      ["DocILE: 25 680 документов (5 680 размеченных + 20 000 unlabeled)",
       "OCR JSON: страницы → блоки → строки → слова (текст + координаты)",
       "Цель 1: ETL в колоночное хранение и аналитику на Spark",
       "Цель 2: классификация слов на поля документа (55 классов + фон)",
       "Цель 3: связывание похожих документов (MinHashLSH)",
       "Цель 4: витрины в ClickHouse, артефакты в Object Storage"])

slide("ETL и оптимизация хранения (Spark)",
      ["28 249 234 слова → Parquet/snappy, 379 МБ (≈10× сжатие от JSON)",
       "Партиционирование по subset (train/val/unlabeled) → partition pruning",
       "Кеширование: повторный count 0,2 с вместо 1,3 мин",
       "DAG: чтение Parquet пропускается, InMemoryTableScan из кеша"],
      img="dag_etl_job4_cache_exchange.png", img_w=10.5)

slide("Модель: классификация слов (KILE)",
      ["Разметка слов: broadcast join bbox с полями, IoU > 0.3",
       "Признаки: TF-IDF (HashingTF 2^18 + IDF) + координаты слова",
       "Модель: логистическая регрессия, CrossValidator (3 фолда) по F1",
       "Дисбаланс классов: фон сэмплирован 15% → 291 571 слово",
       "Результат: F1 = 0.8672, accuracy = 0.8803",
       "Лучшие параметры: regParam=0.01, elasticNetParam=0.0"])

slide("Связывание документов (MinHashLSH)",
      ["3-шинглы текста → MinHash-подписи (5 таблиц) → approxSimilarityJoin",
       "Оценка по прокси-разметке cluster_id (выборка 10 000 документов):",
       "",
       "порог расст. 0.3 (sim ≥ 0.7): 34 198 пар,  precision 0.287, recall 0.005",
       "порог расст. 0.5 (sim ≥ 0.5): 100 615 пар, precision 0.244, recall 0.012",
       "порог расст. 0.7 (sim ≥ 0.3): 127 863 пары, precision 0.243, recall 0.016",
       "",
       "Порог управляет компромиссом precision/recall"])

slide("Хранение: ClickHouse + Object Storage",
      ["ClickHouse (Docker, MergeTree): doc_summary — 25 639 документов,",
       "doc_links — 127 863 пары; агрегации за миллисекунды",
       "Артефакты в бакете docile-ponomarev-andrey-artifacts:",
       "модель, пары связей, витрина doc_summary"],
      img="clickhouse_doc_summary.png", img_w=7.5)

slide("Итоги",
      ["Сквозной пайплайн: JSON → Parquet → ML → LSH → ClickHouse → S3",
       "F1 = 0.8672 (классификация), кривая precision/recall (связывание)",
       "Код: github.com/Andrei810612/docile-bigdata-pipeline",
       "Вычисления воспроизводимы в DataSphere (ноутбук в репозитории)",
       "",
       "Спасибо за внимание!"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
print("OK:", OUT)
