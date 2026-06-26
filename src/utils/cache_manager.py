import os
import sqlite3
import json
import hashlib
from typing import Optional, Dict, Any

class APICacheManager:
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            # Xác định project root động dựa trên vị trí của file này (src/utils/cache_manager.py)
            utils_dir = os.path.dirname(os.path.abspath(__file__))
            src_dir = os.path.dirname(utils_dir)
            project_root = os.path.dirname(src_dir)
            self.db_path = os.path.join(project_root, "cache", "api_cache.db")
        else:
            self.db_path = db_path
            
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Khởi tạo cấu trúc bảng SQLite nếu chưa tồn tại"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    cache_type TEXT NOT NULL,
                    seed_kw TEXT NOT NULL,
                    item_key TEXT NOT NULL,
                    cache_value TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Tạo index để truy vấn nhanh hơn theo phân loại cache
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_type ON api_cache(cache_type)")
            conn.commit()

    def _generate_key(self, cache_type: str, seed_kw: str, item_key: str, context: str = "") -> str:
        """Tạo key băm SHA-256 duy nhất dựa trên các tham số ngữ cảnh đầu vào"""
        raw_str = f"{cache_type}:{seed_kw.lower().strip()}:{item_key.lower().strip()}:{context.lower().strip()}"
        return hashlib.sha256(raw_str.encode('utf-8')).hexdigest()

    def get(self, cache_type: str, seed_kw: str, item_key: str, context: str = "") -> Optional[Dict[str, Any]]:
        """Lấy dữ liệu từ cache"""
        key = self._generate_key(cache_type, seed_kw, item_key, context)
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT cache_value FROM api_cache WHERE cache_key = ?", (key,))
                row = cursor.fetchone()
                if row:
                    return json.loads(row[0])
        except Exception as e:
            print(f"⚠️ Lỗi đọc cache SQLite: {e}")
        return None

    def set(self, cache_type: str, seed_kw: str, item_key: str, value: Dict[str, Any], context: str = ""):
        """Lưu hoặc cập nhật dữ liệu vào cache"""
        key = self._generate_key(cache_type, seed_kw, item_key, context)
        val_str = json.dumps(value, ensure_ascii=False)
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO api_cache (cache_key, cache_type, seed_kw, item_key, cache_value)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (key, cache_type, seed_kw, item_key, val_str)
                )
                conn.commit()
        except Exception as e:
            print(f"⚠️ Lỗi ghi cache SQLite: {e}")

    def clear_cache(self):
        """Xóa toàn bộ dữ liệu cache"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM api_cache")
                conn.commit()
        except Exception as e:
            print(f"⚠️ Lỗi khi xóa cache SQLite: {e}")

    def get_stats(self) -> Dict[str, int]:
        """Thống kê số lượng bản ghi đã được lưu trữ trong cache theo từng phân loại"""
        stats = {
            "spelling": 0,
            "tagger": 0,
            "refiner": 0,
            "total": 0
        }
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT cache_type, COUNT(*) FROM api_cache GROUP BY cache_type")
                rows = cursor.fetchall()
                for row in rows:
                    c_type, count = row
                    if c_type in stats:
                        stats[c_type] = count
                cursor.execute("SELECT COUNT(*) FROM api_cache")
                stats["total"] = cursor.fetchone()[0]
        except Exception as e:
            print(f"⚠️ Lỗi khi truy vấn thống kê cache: {e}")
        return stats
