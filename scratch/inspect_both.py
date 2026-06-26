import pandas as pd

for path in ["output_new.csv", "output.csv"]:
    try:
        df = pd.read_csv(path)
        print(f"File: {path}")
        print(f"  Rows: {len(df)}")
        print(f"  Unique groups: {df['Group'].nunique()}")
    except Exception as e:
        print(f"File: {path} - Error: {e}")
