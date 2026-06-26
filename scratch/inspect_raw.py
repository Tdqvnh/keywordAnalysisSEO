import pandas as pd

encodings = ['utf-8', 'utf-8-sig', 'utf-16', 'latin-1', 'cp1252', 'utf-16-le', 'utf-16-be']
seps = ['\t', ',']

df = None
for enc in encodings:
    for sep in seps:
        try:
            temp_df = pd.read_csv("raw_keywords_data.csv", sep=sep, encoding=enc)
            if len(temp_df.columns) > 1:
                df = temp_df
                print(f"Successfully loaded with encoding='{enc}' and separator='{sep}'")
                break
        except Exception:
            pass
    if df is not None:
        break

if df is not None:
    print("Columns:", list(df.columns))
    print("Shape:", df.shape)
    print("First 15 rows:")
    # Prevent encoding prints to console crashing python
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    for idx, row in df.head(15).iterrows():
        print(f"Row {idx}: {row.to_dict()}")
else:
    print("Failed to load raw_keywords_data.csv with any standard combination.")
