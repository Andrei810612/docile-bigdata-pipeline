"""Загрузка витрины в ClickHouse (single-node, Docker). Запуск: python src/04_load_clickhouse.py
Пароль берётся из переменной окружения CLICKHOUSE_PASSWORD (см. .env), в коде секретов нет."""
import os
from clickhouse_driver import Client
import pyarrow.parquet as pq

DDL = """
CREATE TABLE IF NOT EXISTS docile.doc_summary (
    docid String, subset LowCardinality(String), cluster_id Nullable(Int64),
    max_page UInt16, n_words UInt32
) ENGINE = MergeTree ORDER BY (subset, cluster_id) SETTINGS allow_nullable_key = 1;
CREATE TABLE IF NOT EXISTS docile.doc_links (
    a String, b String, similarity Float32, correct UInt8
) ENGINE = MergeTree ORDER BY (a, b);
"""

def main():
    c = Client(host="localhost", port=9000,
               password=os.environ.get("CLICKHOUSE_PASSWORD", ""))
    c.execute("CREATE DATABASE IF NOT EXISTS docile")
    for q in DDL.split(";"):
        if q.strip():
            c.execute(q)
    c.execute("TRUNCATE TABLE docile.doc_summary")
    c.execute("TRUNCATE TABLE docile.doc_links")
    t = pq.read_table("artifacts/doc_summary.parquet").to_pandas()
    c.execute("INSERT INTO docile.doc_summary VALUES",
              t[["docid", "subset", "cluster_id", "max_page", "n_words"]].to_dict("records"))
    try:
        t2 = pq.read_table("artifacts/links").to_pandas()
    except Exception:
        t2 = None
    if t2 is not None and len(t2):
        t2["correct"] = t2["correct"].astype(int)
        c.execute("INSERT INTO docile.doc_links VALUES",
                  t2[["a", "b", "similarity", "correct"]].to_dict("records"))
    n = c.execute("SELECT count() FROM docile.doc_summary")[0][0]
    print("строк в ClickHouse:", n)

if __name__ == "__main__":
    main()
