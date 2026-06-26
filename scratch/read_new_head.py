import pandas as pd

df = pd.read_excel("raw_keywords_data.csv", engine='openpyxl')

with open("scratch/new_data_head.txt", "w", encoding="utf-8") as f:
    f.write(f"Shape: {df.shape}\n")
    f.write(f"Columns: {list(df.columns)}\n\n")
    f.write("First 50 rows:\n")
    for idx, row in df.head(50).iterrows():
        f.write(f"Row {idx}: Keywords='{row['Keywords']}', Volume={row['Volume']}\n")
