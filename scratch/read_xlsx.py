import pandas as pd

try:
    df = pd.read_excel("raw_keywords_data.csv", engine='openpyxl')
    print("Successfully loaded as Excel using openpyxl engine!")
    print("Columns:", list(df.columns))
    print("Shape:", df.shape)
    print("First 10 rows:")
    for idx, row in df.head(10).iterrows():
        print(f"Row {idx}: {row.to_dict()}")
except Exception as e:
    print("Failed to load as Excel:", e)
