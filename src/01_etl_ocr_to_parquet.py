"""ETL: DocILE OCR JSON -> типизированный parquet (snappy, партиционирование).
Запуск: python src/01_etl_ocr_to_parquet.py
DAG и план запроса: Spark UI на http://localhost:4040 (скриншот для отчёта).

Реальная структура DocILE (проверена 00_inspect.py):
  ocr/<docid>.json         -> {"pages": [{"blocks": [{"lines": [{"words": [{"value", "geometry"}]}]}]}]}
  annotations/<docid>.json -> {"metadata": {"cluster_id", "document_type", ...}, "field_extractions": [...]}
  train.json / val.json / unlabeled-chunk-*.json -> списки docid"""
import json, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, PARQUET_DIR, spark_session
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType, LongType,
                               DoubleType, IntegerType)

WORD_SCHEMA = StructType([
    StructField("docid", StringType(), False),
    StructField("subset", StringType(), True),
    StructField("cluster_id", LongType(), True),
    StructField("doc_type", StringType(), True),
    StructField("page", IntegerType(), False),
    StructField("word_idx", IntegerType(), False),
    StructField("text", StringType(), True),
    StructField("x0", DoubleType(), True),
    StructField("y0", DoubleType(), True),
    StructField("x1", DoubleType(), True),
    StructField("y1", DoubleType(), True),
])

def load_splits():
    """train/val/unlabeled-chunk-* -> {docid: subset}."""
    out = {}
    for name, subset in [("train.json", "train"), ("val.json", "val")]:
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            for docid in json.load(open(p)):
                out[docid] = subset
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "unlabeled-chunk-*.json"))):
        for docid in json.load(open(p)):
            out[docid] = "unlabeled"
    return out

def load_meta(docids):
    """annotations/<docid>.json -> {docid: (cluster_id, doc_type)} по metadata."""
    out = {}
    for docid in docids:
        p = os.path.join(DATA_DIR, "annotations", docid + ".json")
        if not os.path.exists(p):
            continue
        try:
            meta = json.load(open(p)).get("metadata", {})
        except Exception:
            continue
        cid = meta.get("cluster_id")
        try:
            cid = int(cid) if cid is not None else None
        except (ValueError, TypeError):
            cid = None
        out[docid] = (cid, meta.get("document_type"))
    return out

def iter_doc_words(path):
    """ocr/<docid>.json -> (page, word_idx, text, x0, y0, x1, y1); координаты относительные 0..1."""
    try:
        with open(path) as f:
            ocr = json.load(f)
    except Exception:
        return
    for pno, page in enumerate(ocr.get("pages", [])):
        wno = 0
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                for w in line.get("words", []):
                    geo = w.get("geometry")
                    if geo and len(geo) == 2:
                        (x0, y0), (x1, y1) = map(float, geo[0]), map(float, geo[1])
                    else:
                        x0 = y0 = x1 = y1 = None
                    yield (pno, wno, w.get("value"), x0, y0, x1, y1)
                    wno += 1

def iter_words(max_docs=None):
    files = sorted(glob.glob(os.path.join(DATA_DIR, "ocr", "*.json")))
    if max_docs:
        files = files[:max_docs]
    docids = [os.path.splitext(os.path.basename(p))[0] for p in files]
    splits = load_splits()
    meta = load_meta(docids)
    for path, docid in zip(files, docids):
        subset = splits.get(docid, "unlabeled")
        cid, dtype = meta.get(docid, (None, None))
        for (pno, wno, text, x0, y0, x1, y1) in iter_doc_words(path):
            yield (docid, subset, cid, dtype, pno, wno, text, x0, y0, x1, y1)

def main():
    spark = spark_session("docile-etl")
    max_docs = int(os.environ.get("MAX_DOCS", "0")) or None
    rdd = spark.sparkContext.parallelize(iter(iter_words(max_docs)), 64)
    df = spark.createDataFrame(rdd, WORD_SCHEMA)

    # производные признаки (часть schema-on-write)
    df = (df.withColumn("w", F.col("x1") - F.col("x0"))
            .withColumn("h", F.col("y1") - F.col("y0"))
            .withColumn("txt", F.lower(F.col("text")))
            .withColumn("digit_ratio",
                        F.length(F.regexp_replace(F.col("txt"), "[^0-9]", "")) /
                        F.greatest(F.length(F.col("txt")), F.lit(1)))
            .withColumn("is_amount", F.col("txt").rlike(r"[0-9]+[.,][0-9]{2}$").cast("int"))
            .withColumn("is_date", F.col("txt").rlike(r"[0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{2,4}").cast("int")))

    df.cache()                      # пункт "кеширование"
    n = df.count()
    print("строк OCR-слов:", n)

    (df.repartition("subset")       # партиционирование по поднабору
       .write.mode("overwrite")
       .option("maxRecordsPerFile", 2000000)
       .partitionBy("subset")
       .parquet(PARQUET_DIR))
    print("записано в", PARQUET_DIR)
    spark.stop()

if __name__ == "__main__":
    main()
