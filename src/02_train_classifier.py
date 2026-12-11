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

    gt = load_gt()
    bc = spark.sparkContext.broadcast(gt)

    def label(docid, page, x0, y0, x1, y1):
        best, best_iou = "background", 0.3
        for (gp, gx0, gy0, gx1, gy1, ft) in bc.value.get(docid or "", []):
            if gp != page:
                continue
            ix0, iy0 = max(x0, gx0), max(y0, gy0)
            ix1, iy1 = min(x1, gx1), min(y1, gy1)
            iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
            inter = iw * ih
            uw = (x1 - x0) * (y1 - y0) + (gx1 - gx0) * (gy1 - gy0) - inter
            iou = inter / uw if uw > 0 else 0.0
            if iou > best_iou:
                best, best_iou = ft, iou
        return best

    from pyspark.sql.types import StringType
    label_udf = F.udf(label, StringType())
    df = df.withColumn("label", label_udf("docid", "page", "x0", "y0", "x1", "y1"))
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
