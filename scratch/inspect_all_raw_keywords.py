import pandas as pd
from collections import Counter
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')

# Read xlsx/csv
raw_data_csv = "raw_keywords_data.csv"
with open(raw_data_csv, "rb") as f:
    header = f.read(4)
is_excel = (header == b"PK\x03\x04")

if is_excel:
    df = pd.read_excel(raw_data_csv, engine='openpyxl')
else:
    df = pd.read_csv(raw_data_csv, sep='\t', encoding='utf-8')
    if len(df.columns) <= 1:
        df = pd.read_csv(raw_data_csv, sep=',', encoding='utf-8')

col_mapping = {}
for col in df.columns:
    col_lower = str(col).lower().strip()
    if col_lower in ['keywords', 'keyword']:
        col_mapping[col] = 'keyword'
    elif col_lower in ['volume', 'search_volume', 'search volume', 'vol']:
        col_mapping[col] = 'search_volume'

df = df.rename(columns=col_mapping)

print("Total raw keywords:", len(df))

# Let's count some key terms
kws = df['keyword'].astype(str).tolist()
word_counts = Counter()
for kw in kws:
    words = re.findall(r'\w+', kw.lower())
    word_counts.update(words)

print("\nTop 30 most common words:")
for word, count in word_counts.most_common(30):
    print(f"  {word}: {count}")

print("\nSample keywords:")
for i in range(min(50, len(kws))):
    print(f"  - {kws[i]} (Vol: {df['search_volume'].iloc[i] if 'search_volume' in df.columns else 'N/A'})")
