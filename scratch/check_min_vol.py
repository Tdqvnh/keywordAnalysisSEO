import pandas as pd
df = pd.read_csv("output_new.csv")
print("Min search volume in stomach pain output:", df["Search Volume"].min())
print("Total rows:", len(df))
print("Rows with Volume == 0:", len(df[df["Search Volume"] == 0]))
