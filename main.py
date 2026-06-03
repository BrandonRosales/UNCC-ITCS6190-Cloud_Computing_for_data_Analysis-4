from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, count, hour, row_number, round, to_timestamp
from pyspark.sql.window import Window


spark = SparkSession.builder.appName("MusicAnalysis").getOrCreate()

base_path = Path(__file__).resolve().parent
output_root = base_path / "outputs"
output_root.mkdir(exist_ok=True)

logs_pdf = pd.read_csv(base_path / "listening_logs.csv")
logs_pdf["timestamp"] = pd.to_datetime(logs_pdf["timestamp"])
songs_pdf = pd.read_csv(base_path / "songs_metadata.csv")

logs = spark.createDataFrame(logs_pdf)
logs = logs.withColumn("timestamp", to_timestamp("timestamp", "yyyy-MM-dd HH:mm:ss"))
songs = spark.createDataFrame(songs_pdf)

joined = logs.join(songs, "song_id", "inner")

genre_counts = joined.groupBy("user_id", "genre").agg(count("*").alias("listen_count"))
user_genre_rank = Window.partitionBy("user_id").orderBy(col("listen_count").desc(), col("genre").asc())

task1 = (
	genre_counts.withColumn("rank", row_number().over(user_genre_rank))
	.filter(col("rank") == 1)
	.select("user_id", col("genre").alias("favorite_genre"), "listen_count")
)

task2 = logs.groupBy("user_id").agg(round(avg("duration_sec"), 2).alias("average_listen_time_sec"))

totals = logs.groupBy("user_id").agg(count("*").alias("total_listens"))
top_genres = task1.select("user_id", col("listen_count").alias("top_genre_listens"))
task3 = (
	totals.join(top_genres, "user_id")
	.withColumn("genre_loyalty_score", round(col("top_genre_listens") * 100.0 / col("total_listens"), 2))
	.select("user_id", "genre_loyalty_score", "total_listens", "top_genre_listens")
	.orderBy(col("genre_loyalty_score").desc(), col("user_id").asc())
	.limit(10)
)

task4 = (
	logs.withColumn("hour", hour("timestamp"))
	.filter(col("hour") < 5)
	.groupBy("user_id")
	.agg(count("*").alias("night_listens"))
	.orderBy(col("night_listens").desc(), col("user_id").asc())
)


def write_csv(df, name):
	target = output_root / name
	target.mkdir(parents=True, exist_ok=True)
	df.toPandas().to_csv(target / "part-00000.csv", index=False)


write_csv(task1, "task1_favorite_genres")
write_csv(task2, "task2_average_listen_time")
write_csv(task3, "task3_genre_loyalty_top10")
write_csv(task4, "task4_night_owl_users")

spark.stop()
