"""ML: классификация полей KILE по OCR-блокам (Spark MLlib) + подбор гиперпараметров.
Запуск: python src/02_train_classifier.py
Идея: слово получает метку fieldtype, если его bbox пересекается с GT-полем (IoU>0.3), иначе 'background'."""
import json, glob, os, re
from config import DATA_DIR, PARQUET_DIR, MODEL_DIR, spark_session
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import HashingTF, IDF, Tokenizer, VectorAssembler, StringIndexer
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

def load_gt():
    """annotations/<docid>.json -> {docid: [(page, x0,y0,x1,y1, fieldtype), ...]}.
    Читаем только размеченные документы (train.json + val.json)."""
    gt = {}
    docids = []
    for name in ["train.json", "val.json"]:
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            docids.extend(json.load(open(p)))
    for docid in docids:
        p = os.path.join(DATA_DIR, "annotations", docid + ".json")
        if not os.path.exists(p):
            continue
        try:
            with open(p) as f:
                ann = json.load(f)
        except Exception:
            continue
        rows = []
        for fld in ann.get("field_extractions", []):
            ft = fld.get("fieldtype")
            bbox = fld.get("bbox")
            if bbox and ft:
                rows.append((int(fld.get("page", 0)), *map(float, bbox[:4]), ft))
        if rows:
            gt[docid] = rows
    return gt

def main():
    spark = spark_session("docile-ml")
    df = spark.read.parquet(PARQUET_DIR).filter(F.col("subset") != "unlabeled")

    # GT-поля как маленькая таблица -> broadcast hash join вместо Python UDF:
    # слово получает метку поля с максимальным IoU > 0.3, иначе 'background'
    from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
    GT_SCHEMA = StructType([
        StructField("g_docid", StringType()), StructField("g_page", IntegerType()),
        StructField("gx0", DoubleType()), StructField("gy0", DoubleType()),
        StructField("gx1", DoubleType()), StructField("gy1", DoubleType()),
        StructField("fieldtype", StringType()),
    ])
    gt_rows = [(d, p, x0, y0, x1, y1, ft) for d, rows in load_gt().items()
               for (p, x0, y0, x1, y1, ft) in rows]
    gt_df = spark.createDataFrame(gt_rows, GT_SCHEMA)

    j = df.join(F.broadcast(gt_df),
                (df["docid"] == gt_df["g_docid"]) & (df["page"] == gt_df["g_page"]))
    iw = F.greatest(F.lit(0.0), F.least("x1", "gx1") - F.greatest("x0", "gx0"))
    ih = F.greatest(F.lit(0.0), F.least("y1", "gy1") - F.greatest("y0", "gy0"))
    inter = iw * ih
    union = ((F.col("x1") - F.col("x0")) * (F.col("y1") - F.col("y0"))
             + (F.col("gx1") - F.col("gx0")) * (F.col("gy1") - F.col("gy0")) - inter)
    j = j.withColumn("iou", F.when(union > 0, inter / union).otherwise(0.0))

    from pyspark.sql.window import Window
    wnd = Window.partitionBy("docid", "page", "word_idx").orderBy(F.desc("iou"))
    best = (j.filter(F.col("iou") > 0.3)
             .withColumn("rn", F.row_number().over(wnd))
             .filter("rn == 1")
             .select("docid", "page", "word_idx", F.col("fieldtype").alias("hit")))
    df = (df.join(best, ["docid", "page", "word_idx"], "left")
            .withColumn("label", F.coalesce("hit", F.lit("background")))
            .drop("hit"))
    df = df.filter(F.col("text").isNotNull()).withColumn(
        "txt", F.lower(F.regexp_replace(F.col("text"), r"\s+", " ")))

    # баланс: background доминирует -> сэмплируем
    frac = {"background": 0.15}
    df = (df.filter(F.col("label") != "background")
            .unionByName(df.filter(F.col("label") == "background").sampleBy("label", frac, 42)))
    df.cache()
    print("обучающая выборка:", df.count())

    tk = Tokenizer(inputCol="txt", outputCol="tok")
    tf = HashingTF(inputCol="tok", outputCol="tf", numFeatures=1 << 16)
    idf = IDF(inputCol="tf", outputCol="tfidf")
    num_cols = ["x0", "y0", "w", "h", "digit_ratio", "is_amount", "is_date"]
    for c in ["x0", "y0", "w", "h"]:
        df = df.fillna({c: 0.0})
    assembler = VectorAssembler(inputCols=["tfidf"] + num_cols, outputCol="features")
    indexer = StringIndexer(inputCol="label", outputCol="label_idx", handleInvalid="skip")
    lr = LogisticRegression(featuresCol="features", labelCol="label_idx",
                            maxIter=30, regParam=0.05)
    pipe = Pipeline(stages=[tk, tf, idf, assembler, indexer, lr])

    train, test = df.randomSplit([0.8, 0.2], seed=42)
    grid = (ParamGridBuilder()
            .addGrid(lr.regParam, [0.01, 0.05, 0.1])
            .addGrid(lr.elasticNetParam, [0.0, 0.5])
            .build())  # автоматизированный подбор гиперпараметров (идея CASH, Thornton et al. 2013)
    ev = MulticlassClassificationEvaluator(labelCol="label_idx", metricName="f1")
    cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid,
                        evaluator=ev, numFolds=2, parallelism=4)
    model = cv.fit(train)
    pred = model.transform(test)
    f1 = ev.evaluate(pred)
    acc = MulticlassClassificationEvaluator(labelCol="label_idx", metricName="accuracy").evaluate(pred)
    print(f"F1={f1:.4f} accuracy={acc:.4f}")
    print("лучшие параметры:", model.bestModel.stages[-1].extractParamMap())

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.bestModel.write().overwrite().save(MODEL_DIR)
    labels = model.bestModel.stages[4].labels
    with open(os.path.join(MODEL_DIR, "labels.json"), "w") as f:
        json.dump({"labels": labels, "f1": f1, "accuracy": acc}, f, ensure_ascii=False, indent=2)
    spark.stop()

if __name__ == "__main__":
    main()
