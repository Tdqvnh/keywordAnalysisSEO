import pandas as pd

df = pd.read_csv("output_new.csv")

with open("scratch/final_rabies_inspection.txt", "w", encoding="utf-8") as f:
    f.write(f"Total rows: {len(df)}\n")
    f.write(f"Unique groups: {df['Group'].nunique()}\n")
    f.write(f"Unique topics: {df['Topic'].nunique()}\n")
    f.write(f"Unique specializations: {df['Chuyên khoa'].nunique()}\n\n")
    
    f.write("Top 50 Groups by count:\n")
    f.write(df["Group"].value_counts().head(50).to_string())
    f.write("\n\n")
    
    f.write("Sample Silos (First 100 rows):\n")
    f.write(df.head(100).to_string())
    f.write("\n")
