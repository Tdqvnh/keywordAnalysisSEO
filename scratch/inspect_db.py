from src.utils.cache_manager import APICacheManager

manager = APICacheManager()
print(manager.get_stats())
conn = manager.db_path
import sqlite3
c = sqlite3.connect(conn)
cur = c.cursor()
cur.execute("SELECT cache_type, COUNT(*) FROM api_cache GROUP BY cache_type")
print(cur.fetchall())
