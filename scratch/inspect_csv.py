import os
import glob
import time

for path in glob.glob("*.csv"):
    stat = os.stat(path)
    print(f"File: {path}")
    print(f"  Size: {stat.st_size} bytes")
    print(f"  Modified: {time.ctime(stat.st_mtime)}")
    try:
        import pandas as pd
        df = pd.read_csv(path, nrows=3)
        print(f"  Columns: {list(df.columns)}")
    except Exception as e:
        print(f"  Error reading: {e}")
    print()
