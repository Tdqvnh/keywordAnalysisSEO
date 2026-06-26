import os
import sys
import pandas as pd
import json

sys.stdout.reconfigure(encoding='utf-8')

from src.cleaners.semantic_cleaner import PureAISemanticCleaner
from src.classifiers.dynamic_tagger import PureAIDynamicTagger
from main_pipeline import merge_similar_topics, merge_similar_specializations

raw_data_csv = "raw_keywords_data.csv"
seed_keyword = "bệnh dại"

# Initialise
ai_cleaner = PureAISemanticCleaner()
ai_tagger = PureAIDynamicTagger()

# Read
df_raw = pd.read_excel(raw_data_csv, engine='openpyxl')
df_raw = df_raw.rename(columns={'Keywords': 'keyword', 'Volume': 'search_volume'})
df_raw['search_volume'] = pd.to_numeric(df_raw['search_volume'], errors='coerce').fillna(0).astype(int)
df_raw['cpc'] = 0.0
df_raw['kd'] = 0

# Clean
cleaned_pool = ai_cleaner.execute_cleaning(df_raw, seed_kw=seed_keyword)
print(f"Cleaned pool size: {len(cleaned_pool)}")

# Tag
tagged_pool = ai_tagger.process_tagging(cleaned_pool, seed_kw=seed_keyword)
print(f"Tagged pool size: {len(tagged_pool)}")

# Merge topics
tagged_pool = merge_similar_topics(tagged_pool, ai_cleaner.embedder)
# Merge specs
tagged_pool = merge_similar_specializations(tagged_pool, ai_cleaner.embedder)

# Count unique topics and specs
utopics = set(item.topic for item in tagged_pool)
uspecs = set(item.specialization for item in tagged_pool)
print(f"Post-merge unique topics: {len(utopics)}")
print(f"Post-merge unique specs: {len(uspecs)}")

# Buckets
global_intent_buckets = {}
for item in tagged_pool:
    topic_name = (item.topic or "Tổng quan").strip()
    spec_name = (item.specialization or "Tiêu hóa").strip()
    intents = item.search_intents if item.search_intents else [item.search_intent or "Thông tin chung"]
    for intent in intents:
        intent = intent.strip()
        if not intent:
            intent = "Thông tin chung"
            
        bucket_key = (topic_name, spec_name, intent)
        if bucket_key not in global_intent_buckets:
            global_intent_buckets[bucket_key] = []
        global_intent_buckets[bucket_key].append(item)

potential_mains = set()
for bucket_items in global_intent_buckets.values():
    bucket_items.sort(key=lambda x: (-x.search_volume, len(x.keyword)))
    potential_mains.add(bucket_items[0].keyword)

print(f"Total potential main keywords: {len(potential_mains)}")

uncached_spelling = []
from src.groupers.silo_engine import PureAISiloEngine
silo_engine = PureAISiloEngine()
for kw in potential_mains:
    cached_val = silo_engine.cache_manager.get("spelling", "", kw, silo_engine.spelling_instruction)
    if not cached_val:
        uncached_spelling.append(kw)

print(f"Uncached spelling count: {len(uncached_spelling)}")
