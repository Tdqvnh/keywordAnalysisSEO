import pandas as pd

df = pd.read_csv("output_new.csv")
buckets = df.groupby(["Topic", "Chuyên khoa"]).size().reset_index(name="count")

with open("scratch/bucket_inspection.txt", "w", encoding="utf-8") as f:
    f.write(buckets.sort_values(by="count", ascending=False).to_string())
