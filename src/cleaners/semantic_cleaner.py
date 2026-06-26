import pandas as pd
import os
from typing import List
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from src.models.schemas import KeywordItem

class PureAISemanticCleaner:
    def __init__(self):
        # Khởi tạo mô hình Embedding đa ngôn ngữ chạy cục bộ không tốn tài nguyên mạng
        self.embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

    def execute_cleaning(self, df_raw: pd.DataFrame, seed_kw: str) -> List[KeywordItem]:
        print("🧹 [Bước 2] Trạm AI Cleaner: Sử dụng toán học Vector lọc rác ngành và trùng lặp...")
        
        # Sắp xếp Volume giảm đều ngay từ màng lọc thô
        df_raw = df_raw.sort_values(by='search_volume', ascending=False)
        
        # Loại bỏ các dòng trùng khít 100% keyword (giữ dòng có Volume cao nhất, bỏ qua cpc và kd)
        df_deduped = df_raw.drop_duplicates(subset=['keyword'], keep='first').copy()
        
        # Tính toán vector nhúng ngữ nghĩa (Semantic Anchor) cho từ khóa hạt giống
        seed_vector = self.embedder.encode([seed_kw])
        
        raw_keywords = df_deduped['keyword'].astype(str).tolist()
        # Biến đổi toàn bộ cột chữ của file data thành ma trận vector toán học
        kw_embeddings = self.embedder.encode(raw_keywords, show_progress_bar=False)
        
        # Đo khoảng cách Cosine Similarity giữa từng từ khóa và tâm bối cảnh (seed_kw)
        similarities = cosine_similarity(seed_vector, kw_embeddings)[0]
        
        cleaned_items = []
        for idx, row in df_deduped.reset_index(drop=True).iterrows():
            kw_text = str(row['keyword']).strip()
            vol = int(row['search_volume'])
            score = similarities[idx]
            
            # CHỐT CHẶN TOÁN HỌC: Nếu độ tương đồng < 0.25 -> Từ khóa lạc đề (Tự động xóa)
            # Cơ chế này tự động loại bỏ rác: phim, truyện, thời trang, lĩnh vực khác mà không cần rule-base
            if score < 0.25:
                continue
                
            cleaned_items.append(KeywordItem(
                keyword=kw_text,
                search_volume=vol,
                cpc=float(row['cpc']),
                kd=int(row['kd'])
            ))
            
        return cleaned_items