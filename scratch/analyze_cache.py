import sqlite3
import json
import os
from collections import Counter

db_path = "cache/api_cache.db"
if not os.path.exists(db_path):
    print("Database path not found at:", db_path)
    exit()

conn = sqlite3.connect(db_path)
cur = conn.cursor()

# Analyze Tagger entries
cur.execute("SELECT cache_value FROM api_cache WHERE cache_type = 'tagger'")
rows = cur.fetchall()
print(f"Total Tagger Cached Items: {len(rows)}")

topics = Counter()
specs = Counter()
intent_lists = []

for row in rows:
    try:
        val = json.loads(row[0])
        topics[val.get('topic', 'N/A')] += 1
        specs[val.get('specialization', 'N/A')] += 1
        for intent in val.get('search_intents', []):
            intent_lists.append(intent)
    except Exception as e:
        pass

print("\n--- TOP 10 TOPICS IN CACHE ---")
for t, count in topics.most_common(10):
    print(f"  {t}: {count}")

print("\n--- SPECIALIZATIONS IN CACHE ---")
for s, count in specs.most_common(10):
    print(f"  {s}: {count}")

intents_counter = Counter(intent_lists)
print("\n--- TOP 10 INTENTS IN CACHE ---")
for i, count in intents_counter.most_common(10):
    print(f"  {i}: {count}")

# Analyze Refiner entries
cur.execute("SELECT cache_value FROM api_cache WHERE cache_type = 'refiner'")
refiner_rows = cur.fetchall()
print(f"\nTotal Refiner Cached Items: {len(refiner_rows)}")

conn.close()
