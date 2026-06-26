import pandas as pd
import sys

# Configure stdout to avoid Unicode encoding errors on Windows console
sys.stdout.reconfigure(encoding='utf-8')

# Read generated output
df = pd.read_csv("output.csv")

print(f"Total Rows (Silos): {len(df)}")

# 1. Check if group names are 2-3 words
groups = df['Group'].unique()
long_groups = [g for g in groups if len(str(g).split()) < 2 or len(str(g).split()) > 3]
print(f"Number of groups: {len(groups)}")
print(f"Number of groups NOT having 2-3 words: {len(long_groups)}")
if long_groups:
    print(f"Sample invalid group names (first 10): {long_groups[:10]}")

# 2. Check if cause (nguyên nhân) vs symptoms (triệu chứng/dấu hiệu) are separated
# Let's check groups containing symptoms keywords vs cause keywords
symptom_words = ["dấu hiệu", "triệu chứng", "biểu hiện", "trieu chung", "bieu hien", "dau hieu"]
cause_words = ["tại sao", "vì sao", "nguyên nhân", "tai sao", "vi sao", "nguyen nhan"]

cause_groups = [g for g in groups if any(cw in str(g).lower() for cw in cause_words)]
symptom_groups = [g for g in groups if any(sw in str(g).lower() for sw in symptom_words)]

print(f"Cause groups count: {len(cause_groups)}")
print(f"Symptom groups count: {len(symptom_groups)}")

mixed_groups = [g for g in groups if any(cw in str(g).lower() for cw in cause_words) and any(sw in str(g).lower() for sw in symptom_words)]
print(f"Number of mixed cause-symptom groups: {len(mixed_groups)}")

# 3. Check if all raw keywords are parsed and volume threshold is ignored
# Let's count total keywords in final silos
total_kws = 0
kw_set = set()
for idx, row in df.iterrows():
    if pd.notna(row['Main Keyword']):
        total_kws += 1
        kw_set.add(str(row['Main Keyword']).lower().strip())
    if pd.notna(row['Minor Keyword']):
        minors = str(row['Minor Keyword']).split('\n')
        total_kws += len(minors)
        for m in minors:
            kw_set.add(m.lower().strip())
    if pd.notna(row['Semantic keyword']):
        semantics = str(row['Semantic keyword']).split('\n')
        total_kws += len(semantics)
        for s in semantics:
            kw_set.add(s.lower().strip())

print(f"Total keyword occurrences in silos: {total_kws}")
print(f"Unique keywords in silos: {len(kw_set)}")

# Compare with raw keywords data (deduplicated)
try:
    raw_df = pd.read_excel("raw_keywords_data.csv", engine='openpyxl')
except Exception:
    raw_df = pd.read_csv("raw_keywords_data.csv", encoding='utf-8')

# Rename columns if needed
col_mapping = {}
for col in raw_df.columns:
    col_lower = str(col).lower().strip()
    if col_lower in ['keywords', 'keyword']:
        col_mapping[col] = 'keyword'
raw_df = raw_df.rename(columns=col_mapping)

raw_kws = set(raw_df['keyword'].dropna().astype(str).str.lower().str.strip())
print(f"Total unique keywords in raw dataset: {len(raw_kws)}")

# Find out how many raw keywords are captured in the silos after filtering out trash (score < 0.25)
missing_kws = raw_kws - kw_set
print(f"Number of raw keywords NOT in silos (presumably filtered trash): {len(missing_kws)}")
