from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
import os
import sys
# 1. Xóa SPARK_HOME hệ thống để tránh xung đột với PySpark 3.5 đã cài trong env
if 'SPARK_HOME' in os.environ:
    del os.environ['SPARK_HOME']
# 2. Ép buộc Spark sử dụng đúng Python của môi trường ảo hiện tại (spark_fix_env)
# sys.executable chính là đường dẫn đến python.exe đang chạy Django
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

spark = (
    SparkSession.builder
    .appName("SalaryPredictionAPI")
    .config("spark.sql.warehouse.dir", "file:///D:/tmp/hive")
    .config("spark.hadoop.io.native.lib.available", "false")
    .getOrCreate()
)
MODEL_PATH = "file:///D:/tmp/salary_prediction_model"
_model = None
def get_model():
    global _model
    if _model is None:
        _model = PipelineModel.load(MODEL_PATH)
    return _model