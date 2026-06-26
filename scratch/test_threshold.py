import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading model...")
embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

print("Reading data...")
df = pd.read_excel("raw_keywords_data.csv", engine='openpyxl')
df_deduped = df.drop_duplicates(subset=['Keywords'], keep='first').copy()
print("Total unique:", len(df_deduped))

seed_kw = "bệnh dại"
seed_vector = embedder.encode([seed_kw])

raw_keywords = df_deduped['Keywords'].astype(str).tolist()
print("Encoding...")
kw_embeddings = embedder.encode(raw_keywords, show_progress_bar=True)

similarities = cosine_similarity(seed_vector, kw_embeddings)[0]

passed = sum(1 for s in similarities if s >= 0.25)
print(f"Keywords passing threshold >= 0.25: {passed}/{len(df_deduped)}")
