import glob
import os


def _short_path(path):
    """8.3-формат пути: cmd-скрипты Spark не переносят кириллицу в путях."""
    if os.name != "nt":
        return path
    import ctypes
    buf = ctypes.create_unicode_buffer(512)
    ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 512)
    return buf.value or str(path)


def _setup_env():
    if os.name == "nt":
        import sys
        # кириллица в путях ломает cmd-скрипты Spark и запуск python-воркеров
        os.environ.setdefault("PYSPARK_PYTHON", _short_path(sys.executable))
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", _short_path(sys.executable))
        if "JAVA_HOME" not in os.environ:
            jdks = sorted(glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-17*"))
            if jdks:
                os.environ["JAVA_HOME"] = _short_path(jdks[-1])
        if "SPARK_HOME" not in os.environ:
            import pyspark
            os.environ["SPARK_HOME"] = _short_path(os.path.dirname(pyspark.__file__))
        # winutils.exe для записи parquet на Windows (github.com/cdarlint/winutils)
        if "HADOOP_HOME" not in os.environ and os.path.exists(r"C:\hadoop\bin\winutils.exe"):
            os.environ["HADOOP_HOME"] = r"C:\hadoop"
        # hadoop.dll должна быть в PATH до старта JVM (java.library.path = PATH)
        if r"C:\hadoop\bin" not in os.environ.get("PATH", ""):
            os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")


DATA_DIR = os.environ.get("DOCILE_DIR", "data/docile")          # куда download_dataset.sh распаковал данные
PARQUET_DIR = os.environ.get("PARQUET_DIR", "data/parquet")     # выход ETL
MODEL_DIR = os.environ.get("MODEL_DIR", "artifacts/model")      # артефакты модели -> Object Storage
DRIVER_MEM = os.environ.get("SPARK_DRIVER_MEMORY", "8g")
SSHUFFLE = os.environ.get("SPARK_SHUFFLE_PARTITIONS", "16")

def spark_session(name):
    _setup_env()
    from pyspark.sql import SparkSession
    return (SparkSession.builder
            .appName(name)
            .master("local[*]")                      # один вычислительный узел
            .config("spark.driver.memory", DRIVER_MEM)
            .config("spark.sql.shuffle.partitions", SSHUFFLE)
            .config("spark.sql.parquet.compression.codec", "snappy")
            .config("spark.eventLog.enabled", "true")      # история для DAG-скриншотов
            .config("spark.eventLog.dir", "spark-events")
            .config("spark.driver.host", "127.0.0.1")      # стабильный loopback для broadcast/UDF на Windows
            .config("spark.local.dir", os.environ.get("SPARK_LOCAL_DIR", "C:/spark-tmp"))
            .getOrCreate())
