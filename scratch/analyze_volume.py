import pandas as pd

df = pd.read_excel("raw_keywords_data.csv", engine='openpyxl')
df_deduped = df.drop_duplicates(subset=['Keywords'], keep='first').copy()

print("Total unique keywords:", len(df_deduped))
print("Volume >= 100:", len(df_deduped[df_deduped['Volume'] >= 100]))
print("Volume >= 50:", len(df_deduped[df_deduped['Volume'] >= 50]))
print("Volume >= 20:", len(df_deduped[df_deduped['Volume'] >= 20]))
print("Volume >= 10:", len(df_deduped[df_deduped['Volume'] >= 10]))
print("Volume > 0:", len(df_deduped[df_deduped['Volume'] > 0]))
