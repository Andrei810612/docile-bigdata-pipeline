"""Связывание документов: MinHashLSH по 3-шинглам текста; оценка качества по cluster_id.
Запуск: python src/03_lsh_linking.py
Оценка: пара связана верно, если у документов одинаковый cluster_id (прокси-разметка unlabeled)."""
import os
from config import PARQUET_DIR, MODEL_DIR, spark_session
from pyspark.sql import functions as F
from pyspark.ml.feature import RegexTokenizer, NGram, HashingTF, MinHashLSH

def main():
    spark = spark_session("docile-linking")
    words = spark.read.parquet(PARQUET_DIR).filter(F.col("txt").isNotNull())

    docs = (words.groupBy("docid")
                 .agg(F.first("cluster_id").alias("cluster_id"),
                      F.concat_ws(" ", F.collect_list("txt")).alias("text")))
    max_docs = int(os.environ.get("LINK_MAX_DOCS", "50000"))
    docs = docs.limit(max_docs).cache()
    print("документов в связывании:", docs.count())

    tok = RegexTokenizer(inputCol="text", outputCol="tok", pattern=r"\W+", minTokenLength=2)
    ngram = NGram(n=3, inputCol="tok", outputCol="shingles")
    tf = HashingTF(inputCol="shingles", outputCol="vec", numFeatures=1 << 18)
    lsh = MinHashLSH(inputCol="vec", outputCol="hashes", numHashTables=5)
    # MinHashLSH падает на пустых векторах (SPARK-40568): отсекаем документы
    # с < 3 токенами — для них не строится ни одного 3-шингла
    vdf = tf.transform(ngram.transform(tok.transform(docs)))
    vdf = vdf.filter(F.size("tok") >= 3)
    print("документов с шинглами:", vdf.count())
    m = lsh.fit(vdf)
    # в джойн оставляем только нужное: текст документа не таскаем через shuffle
    mh = m.transform(vdf).select("docid", "cluster_id", "vec", "hashes")

    threshold = float(os.environ.get("JACCARD", "0.5"))
    pairs = (m.approxSimilarityJoin(mh, mh, threshold, "jaccard")
               .filter(F.col("datasetA.docid") < F.col("datasetB.docid"))
               .select(F.col("datasetA.docid").alias("a"),
                       F.col("datasetB.docid").alias("b"),
                       F.col("datasetA.cluster_id").alias("ca"),
                       F.col("datasetB.cluster_id").alias("cb"),
                       F.round(1 - F.col("jaccard"), 4).alias("similarity")))
    pairs = pairs.withColumn("correct", (F.col("ca").isNotNull()) & (F.col("ca") == F.col("cb")))

    n_pairs = pairs.count()
    n_correct = pairs.filter("correct").count()
    precision = n_correct / n_pairs if n_pairs else 0.0

    true_pairs = (docs.filter(F.col("cluster_id").isNotNull())
                      .groupBy("cluster_id").count()
                      .agg(F.sum(F.col("count") * (F.col("count") - 1) / 2).alias("tp"))
                      .first()["tp"] or 0)
    recall = n_correct / true_pairs if true_pairs else 0.0
    print(f"пар найдено: {n_pairs}, верных: {n_correct}")
    print(f"precision={precision:.4f} recall={recall:.4f}")

    os.makedirs(os.path.join(MODEL_DIR, "..", "links"), exist_ok=True)
    links_dir = os.environ.get("LINKS_DIR", "artifacts/links")
    (pairs.coalesce(4).write.mode("overwrite").parquet(links_dir))
    doc_summary = (words.groupBy("docid")
                        .agg(F.first("subset").alias("subset"),
                             F.first("cluster_id").alias("cluster_id"),
                             F.max("page").alias("max_page"),
                             F.count("*").alias("n_words")))
    doc_summary.write.mode("overwrite").parquet("artifacts/doc_summary.parquet")
    spark.stop()

if __name__ == "__main__":
    main()
