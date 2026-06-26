import os
import sys
import json
import pandas as pd
import time
import random
from dotenv import load_dotenv
from typing import List

# Định cấu hình lại encoding của stdout để tránh lỗi Unicode trên Windows
sys.stdout.reconfigure(encoding='utf-8')
# Tải cấu hình môi trường từ file .env trước khi import các thư viện khác
load_dotenv()

from src.cleaners.semantic_cleaner import PureAISemanticCleaner
from src.classifiers.dynamic_tagger import PureAIDynamicTagger
from src.groupers.silo_engine import PureAISiloEngine
from src.groupers.semantic_refiner import PureAISemanticRefiner
from src.models.schemas import KeywordItem, IntentGroup
from src.utils.serp_scraper import get_google_search_urls, filter_noise_urls
from sklearn.metrics.pairwise import cosine_similarity

def merge_similar_topics(tagged_pool: List[KeywordItem], embedder) -> List[KeywordItem]:
    """Sử dụng mô hình embedding để chuẩn hóa và gộp các tên Topic đồng nghĩa về mặt ngữ nghĩa"""
    # 1. Thu thập thông tin các topic hiện có
    topic_info = {} # topic_name -> { "max_vol": int, "count": int }
    for item in tagged_pool:
        t = item.topic or "Tổng quan"
        t = t.strip()
        if not t:
            t = "Tổng quan"
        if t not in topic_info:
            topic_info[t] = {"max_vol": 0, "count": 0}
        topic_info[t]["max_vol"] = max(topic_info[t]["max_vol"], item.search_volume)
        topic_info[t]["count"] += 1
        
    unique_topics = list(topic_info.keys())
    if len(unique_topics) <= 1:
        return tagged_pool
        
    # 2. Tạo embeddings cho tất cả các tên topic độc bản
    embeddings = embedder.encode(unique_topics, show_progress_bar=False)
    
    # 3. Tính toán ma trận Cosine Similarity
    sim_matrix = cosine_similarity(embeddings)
    
    # 4. Gộp nhóm các topic có độ tương đồng >= 0.80
    visited = set()
    topic_mapping = {} # original_topic -> canonical_topic
    
    for i, topic in enumerate(unique_topics):
        if topic in visited:
            continue
            
        similar_indices = []
        for j in range(len(unique_topics)):
            if sim_matrix[i][j] >= 0.80:
                similar_indices.append(j)
                
        # Trong số các topic tương đồng, chọn topic có từ khóa volume cao nhất làm canonical đại diện
        similar_topics = [unique_topics[idx] for idx in similar_indices]
        canonical_topic = max(similar_topics, key=lambda x: topic_info[x]["max_vol"])
        
        for t in similar_topics:
            topic_mapping[t] = canonical_topic
            visited.add(t)
            
    # 5. Cập nhật lại topic cho từng item và in log báo cáo việc gộp
    print("\n🔄 [Topic Merge] Tiến hành gộp các chủ đề tương đồng về ngữ nghĩa...")
    merged_count = 0
    for item in tagged_pool:
        orig = item.topic or "Tổng quan"
        orig = orig.strip()
        if not orig:
            orig = "Tổng quan"
        canon = topic_mapping.get(orig, orig)
        if canon != orig:
            item.topic = canon
            merged_count += 1
            
    # Phân nhóm log gộp
    merged_groups = {}
    for orig, canon in topic_mapping.items():
        if orig != canon:
            if canon not in merged_groups:
                merged_groups[canon] = []
            merged_groups[canon].append(orig)
            
    for canon, origs in merged_groups.items():
        print(f"   🔹 Gộp {origs} -> '{canon}'")
        
    print(f"✅ Đã gộp thành công {merged_count} từ khóa từ {len(unique_topics)} chủ đề xuống còn {len(unique_topics) - len(merged_groups)} chủ đề chuẩn hóa.\n")
    return tagged_pool

def get_normalized_words(text: str) -> str:
    """Chuẩn hóa văn bản và sắp xếp các từ để phát hiện đảo chữ/đảo từ"""
    cleaned = text.lower().strip()
    for char in [".", ",", "?", "!", "-", "_"]:
        cleaned = cleaned.replace(char, " ")
    words = cleaned.split()
    return " ".join(sorted(words))

def is_conflicting_intents(intent_a: str, intent_b: str) -> bool:
    """Ngăn chặn gộp nhóm nếu một bên hỏi về nguyên nhân và một bên nói về triệu chứng"""
    a_lower = intent_a.lower()
    b_lower = intent_b.lower()
    
    symptom_keywords = ["dấu hiệu", "triệu chứng", "biểu hiện", "trieu chung", "bieu hien", "dau hieu"]
    cause_keywords = ["tại sao", "vì sao", "nguyên nhân", "tai sao", "vi sao", "nguyen nhan"]
    
    has_symptom_a = any(k in a_lower for k in symptom_keywords)
    has_cause_a = any(k in a_lower for k in cause_keywords)
    
    has_symptom_b = any(k in b_lower for k in symptom_keywords)
    has_cause_b = any(k in b_lower for k in cause_keywords)
    
    if (has_symptom_a and has_cause_b) or (has_cause_a and has_symptom_b):
        return True
    return False

def merge_similar_specializations(tagged_pool: List[KeywordItem], embedder) -> List[KeywordItem]:
    """Sử dụng mô hình embedding để chuẩn hóa và gộp các tên Chuyên khoa đồng nghĩa về mặt ngữ nghĩa"""
    spec_info = {} # spec_name -> { "max_vol": int, "count": int }
    for item in tagged_pool:
        s = item.specialization or "Tiêu hóa"
        s = s.strip()
        if not s:
            s = "Tiêu hóa"
        if s not in spec_info:
            spec_info[s] = {"max_vol": 0, "count": 0}
        spec_info[s]["max_vol"] = max(spec_info[s]["max_vol"], item.search_volume)
        spec_info[s]["count"] += 1
        
    unique_specs = list(spec_info.keys())
    if len(unique_specs) <= 1:
        return tagged_pool
        
    embeddings = embedder.encode(unique_specs, show_progress_bar=False)
    sim_matrix = cosine_similarity(embeddings)
    
    visited = set()
    spec_mapping = {} # original_spec -> canonical_spec
    
    for i, spec in enumerate(unique_specs):
        if spec in visited:
            continue
            
        similar_indices = []
        for j in range(len(unique_specs)):
            if sim_matrix[i][j] >= 0.78:
                similar_indices.append(j)
                
        similar_specs = [unique_specs[idx] for idx in similar_indices]
        canonical_spec = max(similar_specs, key=lambda x: spec_info[x]["max_vol"])
        
        for t in similar_specs:
            spec_mapping[t] = canonical_spec
            visited.add(t)
            
    print("\n🔄 [Specialization Merge] Tiến hành gộp các chuyên khoa tương đồng về ngữ nghĩa...")
    merged_count = 0
    for item in tagged_pool:
        orig = item.specialization or "Tiêu hóa"
        orig = orig.strip()
        if not orig:
            orig = "Tiêu hóa"
        canon = spec_mapping.get(orig, orig)
        if canon != orig:
            item.specialization = canon
            merged_count += 1
            
    merged_groups = {}
    for orig, canon in spec_mapping.items():
        if orig != canon:
            if canon not in merged_groups:
                merged_groups[canon] = []
            merged_groups[canon].append(orig)
            
    for canon, origs in merged_groups.items():
        print(f"   🔹 Gộp chuyên khoa {origs} -> '{canon}'")
        
    print(f"✅ Đã gộp thành công {merged_count} chuyên khoa từ {len(unique_specs)} xuống còn {len(unique_specs) - len(merged_groups)} chuyên khoa chuẩn hóa.\n")
    return tagged_pool

# Bộ nhớ cache cục bộ để lưu trữ embeddings của tên Intent để tối ưu hóa CPU
_intent_embeddings_cache = {}

def get_intent_embeddings(intent_names: List[str], embedder) -> List:
    """Lấy embeddings của intent từ cache cục bộ hoặc mã hóa hàng loạt nếu chưa có"""
    uncached_names = []
    for name in intent_names:
        if name not in _intent_embeddings_cache:
            uncached_names.append(name)
            
    if uncached_names:
        encoded = embedder.encode(uncached_names, show_progress_bar=False)
        for name, vec in zip(uncached_names, encoded):
            _intent_embeddings_cache[name] = vec
            
    return [_intent_embeddings_cache[name] for name in intent_names]

def merge_similar_intents_in_cluster(silos: List[IntentGroup], embedder) -> List[IntentGroup]:
    """Gộp các IntentGroup trong cùng một cụm (Topic, Chuyên khoa) nếu tên Intent (Group) của chúng tương đồng ngữ nghĩa >= 0.78 hoặc trùng nhau khi chuẩn hóa đảo chữ"""
    if len(silos) <= 1:
        return silos

    intent_names = [s.intent_name for s in silos]
    norm_names = [get_normalized_words(name) for name in intent_names]
    
    embeddings = get_intent_embeddings(intent_names, embedder)
    sim_matrix = cosine_similarity(embeddings)
    
    visited = set()
    intent_mapping = {}  # original_intent -> canonical_intent
    silo_vols = {s.intent_name: s.total_volume for s in silos}
    
    for i, intent in enumerate(intent_names):
        if intent in visited:
            continue
            
        similar_indices = []
        for j in range(len(intent_names)):
            is_same_words = (norm_names[i] == norm_names[j])
            is_similar_embedding = (sim_matrix[i][j] >= 0.78)
            
            if (is_same_words or is_similar_embedding) and not is_conflicting_intents(intent, intent_names[j]):
                similar_indices.append(j)
                
        similar_intents = [intent_names[idx] for idx in similar_indices]
        canonical_intent = max(similar_intents, key=lambda x: silo_vols.get(x, 0))
        
        for t in similar_intents:
            intent_mapping[t] = canonical_intent
            visited.add(t)
            
    # 5. Tiến hành gộp và cấu trúc lại các silo
    merged_buckets = {}  # canonical_intent -> List[IntentGroup]
    for s in silos:
        canon = intent_mapping.get(s.intent_name, s.intent_name)
        if canon not in merged_buckets:
            merged_buckets[canon] = []
        merged_buckets[canon].append(s)
        
    final_merged_silos = []
    
    for canon_name, grouped_silos in merged_buckets.items():
        if len(grouped_silos) == 1:
            silo = grouped_silos[0]
            silo.intent_name = canon_name
            final_merged_silos.append(silo)
            continue
            
        # Gộp nhiều silo
        seen_kws = set()
        keyword_pool = []
        
        for s in grouped_silos:
            all_silo_kws = []
            if s.main_keyword:
                all_silo_kws.append(s.main_keyword)
            all_silo_kws.extend(s.minor_keywords)
            all_silo_kws.extend(s.semantic_keywords)
            
            for kw in all_silo_kws:
                key = kw.keyword.lower().strip()
                if key not in seen_kws:
                    seen_kws.add(key)
                    kw.keyword_role = None
                    keyword_pool.append(kw)
                    
        if not keyword_pool:
            continue
            
        # Sắp xếp pool từ khóa: Volume giảm dần, độ dài tăng dần
        keyword_pool.sort(key=lambda x: (-x.search_volume, len(x.keyword)))
        
        # Xây dựng silo mới
        new_silo = IntentGroup(intent_name=canon_name)
        
        # 1. Main Keyword
        main_kw = keyword_pool[0]
        main_kw.keyword_role = "Main Keyword"
        main_kw.subtopic = ""
        main_kw.keyword_scale = None
        new_silo.main_keyword = main_kw
        new_silo.total_volume += main_kw.search_volume
        
        # Lọc trùng tuyệt đối
        filtered_remaining = []
        for item in keyword_pool[1:]:
            if item.keyword.lower().strip() == main_kw.keyword.lower().strip():
                continue
            filtered_remaining.append(item)
            
        # 2. Minor Keywords (tối đa 5 từ)
        num_minors = min(5, len(filtered_remaining))
        for i in range(num_minors):
            minor_kw = filtered_remaining[i]
            minor_kw.keyword_role = "Minor Keyword"
            minor_kw.subtopic = ""
            minor_kw.keyword_scale = None
            new_silo.minor_keywords.append(minor_kw)
            new_silo.total_volume += minor_kw.search_volume
            
        # 3. Semantic Keywords (phần còn lại)
        for i in range(num_minors, len(filtered_remaining)):
            semantic_kw = filtered_remaining[i]
            semantic_kw.keyword_role = "Semantic Keyword"
            vol = semantic_kw.search_volume
            if vol < 300:
                semantic_kw.keyword_scale = "Long-tail (Nhóm ngách)"
            else:
                semantic_kw.keyword_scale = "Short-tail (Phổ biến)"
            new_silo.semantic_keywords.append(semantic_kw)
            new_silo.total_volume += semantic_kw.search_volume
            
        # Log việc gộp các intent
        orig_names = [s.intent_name for s in grouped_silos if s.intent_name != canon_name]
        if orig_names:
            print(f"   🔄 [Intent Merge] Gộp các intent {orig_names} -> '{canon_name}'")
            
        final_merged_silos.append(new_silo)
        
    return final_merged_silos

def clean_group_name(name: str) -> str:
    name = str(name).strip()
    words = name.split()
    if len(words) <= 3 and len(words) >= 2:
        return name
    
    # Prefix mapping to drop
    prefixes_to_drop = [
        "nguy cơ", "khả năng", "thời gian", "thời điểm", "tư vấn", "thông tin",
        "quy trình", "đánh giá", "biện pháp", "phương pháp", "hướng dẫn",
        "quy định", "biểu hiện", "dấu hiệu", "triệu chứng", "hậu quả", "rủi ro",
        "ảnh hưởng", "kiêng khem", "kiêng cữ", "địa điểm", "chi phí", "giai đoạn",
        "lý do", "mức độ", "tiên lượng", "tình huống", "đặc điểm", "giải đáp",
        "phân biệt", "tác dụng", "kiểm tra", "xử lý", "sơ cứu", "chăm sóc",
        "điều trị", "phòng ngừa", "lây nhiễm", "vấn đề", "tin tức", "sự cố",
        "phác đồ", "vắc xin", "vắc-xin", "bệnh dại", "lây truyền", "bị", "nơi",
        "tìm hiểu", "quan niệm", "hành vi", "tập tính", "chi phí", "giá"
    ]
    
    suffixes_to_drop = [
        "ban đầu", "uy tín", "hàng ngày", "y tế", "nguy hiểm", "thực tế",
        "chuyên môn", "bất thường", "nghiêm trọng", "cụ thể", "chi tiết"
    ]
    
    changed = True
    while changed:
        changed = False
        lower_name = name.lower()
        
        # Check prefixes
        for prefix in prefixes_to_drop:
            if lower_name.startswith(prefix + " "):
                name = name[len(prefix):].strip()
                lower_name = name.lower()
                changed = True
                break
                
        # Check suffixes
        for suffix in suffixes_to_drop:
            if lower_name.endswith(" " + suffix):
                name = name[:-len(suffix)].strip()
                lower_name = name.lower()
                changed = True
                break
                
    # If still > 3 words, take the first 3 words
    words = name.split()
    if len(words) > 3:
        name = " ".join(words[:3])
    elif len(words) < 2:
        if len(words) == 1:
            name = name + " dại"
        else:
            name = "Thông tin dại"
            
    # Capitalize the first letter
    if name:
        name = name[0].upper() + name[1:]
        
    return name

def execute_pure_ai_automation_flow(raw_data_csv: str, seed_keyword: str):
    print("====================================================================")
    print("🧠 ANTIGRAVITY PIPELINE — FULLY AI-DRIVEN ENGINE PRODUCTION 🧠")
    print("====================================================================\n")
    
    # 1. Đảm bảo file dữ liệu tồn tại
    if not os.path.exists(raw_data_csv):
        raise FileNotFoundError(f"❌ Không tìm thấy file dữ liệu đầu vào tại: {os.path.abspath(raw_data_csv)}")

    # 2. Kiểm tra API Key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        print("⚠️  [Cảnh báo] Chưa cấu hình GEMINI_API_KEY trong file .env")
        print("👉 Vui lòng mở file .env và thay thế 'your_gemini_api_key_here' bằng API Key của bạn để chạy phần AI.")
        print("👉 Tiến trình sẽ chạy bước Lọc Rác Ngữ Nghĩa (Local Model) và dùng dữ liệu mặc định ở các bước AI.\n")

    # 3. Khởi tạo các trạm xử lý dữ liệu
    print("🤖 Đang khởi tạo các trạm AI...")
    ai_cleaner = PureAISemanticCleaner()
    ai_tagger = PureAIDynamicTagger()
    silo_engine = PureAISiloEngine()
    silo_refiner = PureAISemanticRefiner()
    
    # Đọc dữ liệu thô với cơ chế linh hoạt phát hiện định dạng Excel hoặc CSV
    try:
        with open(raw_data_csv, "rb") as f:
            header = f.read(4)
        is_excel = (header == b"PK\x03\x04")
        
        if is_excel:
            df_raw = pd.read_excel(raw_data_csv, engine='openpyxl')
            print(f"📖 Phát hiện định dạng Excel. Đã đọc thành công {len(df_raw)} dòng.")
        else:
            df_raw = pd.read_csv(raw_data_csv, sep='\t', encoding='utf-8')
            if len(df_raw.columns) <= 1:
                df_raw = pd.read_csv(raw_data_csv, sep=',', encoding='utf-8')
    except Exception:
        try:
            df_raw = pd.read_csv(raw_data_csv, sep='\t', encoding='utf-8-sig')
            if len(df_raw.columns) <= 1:
                df_raw = pd.read_csv(raw_data_csv, sep=',', encoding='utf-8-sig')
        except Exception as e:
            raise ValueError(f"❌ Không thể đọc file dữ liệu {raw_data_csv}: {e}")
            
    # Chuẩn hóa tên cột để xử lý đồng bộ
    col_mapping = {}
    for col in df_raw.columns:
        col_lower = str(col).lower().strip()
        if col_lower in ['keywords', 'keyword']:
            col_mapping[col] = 'keyword'
        elif col_lower in ['volume', 'search_volume', 'search volume', 'vol']:
            col_mapping[col] = 'search_volume'
        elif col_lower == 'cpc':
            col_mapping[col] = 'cpc'
        elif col_lower == 'kd':
            col_mapping[col] = 'kd'
            
    df_raw = df_raw.rename(columns=col_mapping)
    
    if 'keyword' not in df_raw.columns:
        raise ValueError(f"❌ Không tìm thấy cột từ khóa ('keyword' hoặc 'Keywords') trong file dữ liệu. Các cột hiện có: {list(df_raw.columns)}")
    
    if 'search_volume' in df_raw.columns:
        # Chuyển đổi sang kiểu số và làm sạch dữ liệu
        df_raw['search_volume'] = pd.to_numeric(df_raw['search_volume'], errors='coerce').fillna(0).astype(int)
    else:
        df_raw['search_volume'] = 0
        
    if 'cpc' not in df_raw.columns:
        df_raw['cpc'] = 0.0
    else:
        df_raw['cpc'] = pd.to_numeric(df_raw['cpc'], errors='coerce').fillna(0.0)
        
    if 'kd' not in df_raw.columns:
        df_raw['kd'] = 0
    else:
        df_raw['kd'] = pd.to_numeric(df_raw['kd'], errors='coerce').fillna(0).astype(int)
    
    # Bước 2: Lọc rác ngoài ngành bằng màng lọc toán học Cosine Similarity
    cleaned_pool = ai_cleaner.execute_cleaning(df_raw, seed_kw=seed_keyword)
    print(f"✅ Đã lọc xong. Giữ lại {len(cleaned_pool)}/{len(df_raw)} từ khóa phù hợp ngữ nghĩa.\n")
    
    # Bước 3, 4, 5: Gọi AI gán nhãn Intent và phân cấp Taxonomy
    print("🏷️  Đang tiến hành gán nhãn chủ đề và ý định tìm kiếm (Intent)...")
    tagged_pool = ai_tagger.process_tagging(cleaned_pool, seed_kw=seed_keyword)
    print("✅ Đã hoàn thành gán nhãn.\n")
    
    # Chuẩn hóa và gộp các Topic tương đồng ngữ nghĩa (Hướng 1)
    tagged_pool = merge_similar_topics(tagged_pool, ai_cleaner.embedder)
    
    # Chuẩn hóa và gộp các Chuyên khoa tương đồng ngữ nghĩa (Giải pháp A)
    tagged_pool = merge_similar_specializations(tagged_pool, ai_cleaner.embedder)
    
    # Bước 6 & 7: Gom nhóm theo (Topic, Chuyên khoa) trước, sau đó xây dựng cấu trúc Silo và tinh chỉnh ngữ nghĩa
    print("👑 Đang gom nhóm theo Topic & Chuyên khoa và xây dựng cấu trúc Silo...")
    
    # --- TỐI ƯU HÓA: SỬA LỖI CHÍNH TẢ SONG SONG TOÀN CỤC CHO CÁC MAIN KEYWORD TIỀM NĂNG ---
    try:
        from google.genai import types
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        # 1. Gom nhóm toàn cục giống hệt logic nội bộ của silo_engine để tìm potential main keywords
        global_intent_buckets = {}
        for item in tagged_pool:
            topic_name = (item.topic or "Tổng quan").strip()
            spec_name = (item.specialization or "Tiêu hóa").strip()
            if not topic_name:
                topic_name = "Tổng quan"
            if not spec_name:
                spec_name = "Tiêu hóa"
                
            intents = item.search_intents if item.search_intents else [item.search_intent or "Thông tin chung"]
            for intent in intents:
                intent = intent.strip()
                if not intent:
                    intent = "Thông tin chung"
                bucket_key = (topic_name, spec_name, intent)
                if bucket_key not in global_intent_buckets:
                    global_intent_buckets[bucket_key] = []
                item_clone = item.model_copy() if hasattr(item, 'model_copy') else item.copy()
                item_clone.search_intent = intent
                global_intent_buckets[bucket_key].append(item_clone)
                
        # 2. Lấy từ khóa chính có Volume cao nhất trong mỗi nhóm
        potential_mains = set()
        for bucket_items in global_intent_buckets.values():
            bucket_items.sort(key=lambda x: (-x.search_volume, len(x.keyword)))
            potential_mains.add(bucket_items[0].keyword)
            
        # 3. Đọc prompt sửa chính tả
        with open(os.path.join("templates", "spelling_prompt.txt"), "r", encoding="utf-8") as f:
            spelling_instruction = f.read()
            
        # 4. Kiểm tra cache
        uncached_spelling = []
        for kw in potential_mains:
            cached_val = silo_engine.cache_manager.get("spelling", "", kw, spelling_instruction)
            if not cached_val:
                uncached_spelling.append(kw)
                
        if uncached_spelling:
            print(f"   🤖 [API Call] Phát hiện {len(uncached_spelling)} từ khóa chính tiềm năng chưa có trong cache chính tả.")
            print(f"   🤖 Tiến hành sửa lỗi chính tả song song bằng Batch (ThreadPoolExecutor)...")
            
            # Chia nhóm 100 từ khóa
            batch_size = 100
            chunks = []
            for i in range(0, len(uncached_spelling), batch_size):
                chunks.append((uncached_spelling[i:i+batch_size], i))
                
            batch_instruction = """ROLE:
You are an expert Vietnamese Linguistic Advisor and Medical Grammar Corrector.

TASK:
Analyze the provided list of keywords. Each keyword represents a search query, but it may contain speed-typing typos (Telex errors like 'nguoc' instead of 'ngược', 'd dầy' instead of 'dạ dày'), regional dialects (e.g., 'bao tử' vs 'dạ dày'), or conceptual confusions (e.g., mixing 'HPV' with 'HP' in stomach disease contexts).

For each keyword, return the corrected version. If the keyword is already 100% correct, return the original string exactly as input.

Return a JSON array of objects matching this schema:
[
  {
    "original": "exact original keyword string",
    "corrected": "exact corrected keyword string"
  }
]
STRICTLY FORBIDDEN: Do not write explanations, do not provide intro/outro, do not wrap in anything else. Your output must be a valid JSON array."""

            from src.utils.api_helper import call_gemini_with_retry

            def process_spelling_chunk(chunk_data):
                chunk, start_idx = chunk_data
                prompt = f"""Hãy phân tích danh sách từ khóa y khoa sau và sửa lỗi chính tả (lỗi Telex, lỗi gõ phím, vùng miền, thuật ngữ y khoa sai cấu trúc...).
Nếu từ khóa đã chính xác 100%, hãy giữ nguyên.

Danh sách từ khóa cần kiểm tra chính tả:
{json.dumps(chunk, ensure_ascii=False, indent=2)}"""
                
                try:
                    response = call_gemini_with_retry(
                        silo_engine.client,
                        silo_engine.model_name,
                        prompt,
                        types.GenerateContentConfig(
                            system_instruction=batch_instruction,
                            response_mime_type="application/json",
                            response_schema=types.Schema(
                                type=types.Type.ARRAY,
                                items=types.Schema(
                                    type=types.Type.OBJECT,
                                    properties={
                                        "original": types.Schema(type=types.Type.STRING),
                                        "corrected": types.Schema(type=types.Type.STRING)
                                    },
                                    required=["original", "corrected"]
                                )
                            )
                        )
                    )
                    return (start_idx, json.loads(response.text))
                except Exception as chunk_exc:
                    print(f"   ⚠️ Lỗi ở nhóm chính tả {start_idx + 1}-{min(start_idx + batch_size, len(uncached_spelling))}: {chunk_exc}")
                    return (start_idx, [])
            
            spelling_results = {}
            total_chunks = len(chunks)
            completed_chunks = 0
            with ThreadPoolExecutor(max_workers=10) as executor:
                futures = {executor.submit(process_spelling_chunk, c_data): c_data[1] for c_data in chunks}
                for future in as_completed(futures):
                    start_idx, chunk_results = future.result()
                    chunk = uncached_spelling[start_idx : start_idx + batch_size]
                    
                    # Cập nhật kết quả từ batch
                    received_originals = set()
                    for res in chunk_results:
                        if 'original' in res and 'corrected' in res:
                            orig = res['original']
                            corr = res['corrected']
                            spelling_results[orig] = corr
                            received_originals.add(orig.lower().strip())
                            
                            # Ghi vào SQLite cache ngay lập tức để giữ tiến độ
                            silo_engine.cache_manager.set(
                                "spelling", "", orig, {"fixed_keyword": corr}, spelling_instruction
                            )
                    
                    # Dự phòng cho các từ khóa không có trong kết quả trả về của LLM
                    for kw in chunk:
                        if kw.lower().strip() not in received_originals:
                            spelling_results[kw] = kw
                            silo_engine.cache_manager.set(
                                "spelling", "", kw, {"fixed_keyword": kw}, spelling_instruction
                            )
                            
                    completed_chunks += 1
                    print(f"   🔹 Đã sửa chính tả: {completed_chunks}/{total_chunks} nhóm...", flush=True)
            print("   ✅ Đã sửa lỗi chính tả và làm ấm bộ nhớ cache cho tất cả từ khóa chính.", flush=True)
    except Exception as e:
        print(f"⚠️ Không thể thực hiện sửa lỗi chính tả song song toàn cục: {e}")
    # ---------------------------------------------------------------------------------
    
    # Gom nhóm theo cặp (Topic, Chuyên khoa)
    topic_buckets = {}
    for item in tagged_pool:
        topic_name = (item.topic or "Tổng quan").strip()
        spec_name = (item.specialization or "Tiêu hóa").strip()
        if not topic_name:
            topic_name = "Tổng quan"
        if not spec_name:
            spec_name = "Tiêu hóa"
            
        bucket_key = (topic_name, spec_name)
        if bucket_key not in topic_buckets:
            topic_buckets[bucket_key] = []
        topic_buckets[bucket_key].append(item)

    # --- TỐI ƯU HÓA: PHÂN TÍCH NGỮ NGHĨA REFINER SONG SONG TOÀN CỤC ---
    all_initial_silos = {}
    try:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        # 1. Chạy nhanh silo_engine dựng silo ban đầu cho tất cả các cụm (100% cache-hit chính tả)
        print("📁 Đang xây dựng cấu trúc Silo ban đầu cho tất cả các cụm...")
        for bucket_key, topic_items in topic_buckets.items():
            all_initial_silos[bucket_key] = silo_engine.build_silos(topic_items)
            
        # 2. Thu thập toàn bộ các semantic/minor keywords trên tất cả các silo để lọc cache
        parent_map = {} # (keyword_text_lower, parent_intent_name) -> { "item": KeywordItem, "silo": IntentGroup }
        for bucket_key, initial_silos in all_initial_silos.items():
            for silo in initial_silos:
                semantic_kws = silo.minor_keywords + silo.semantic_keywords
                for item in semantic_kws:
                    key = (item.keyword.lower().strip(), silo.intent_name)
                    parent_map[key] = {"item": item, "silo": silo}
                    
        # 3. Đọc prompt refinement
        with open(os.path.join("templates", "refinement_prompt.txt"), "r", encoding="utf-8") as f:
            refinement_instruction = f.read()
            
        # 4. Phân loại cached và uncached toàn cục
        global_refiner_uncached = []
        for (kw_text_lower, parent_intent), data in parent_map.items():
            context = f"{parent_intent}:{refinement_instruction}"
            cached_val = silo_refiner.cache_manager.get("refiner", seed_keyword, data["item"].keyword, context)
            if not cached_val:
                global_refiner_uncached.append(data)
                
        # 5. Phân tích các từ khóa chưa có cache bằng luồng song song (Batch Size = 100, Concurrency = 10)
        if global_refiner_uncached:
            print(f"   🤖 [API Call] Phát hiện {len(global_refiner_uncached)} từ khóa refiner chưa có trong cache.")
            print(f"   🤖 Tiến hành phân tích và sửa cấu trúc ngữ nghĩa song song toàn cục...")
            
            batch_size = 100
            chunks = []
            for i in range(0, len(global_refiner_uncached), batch_size):
                chunks.append((global_refiner_uncached[i:i+batch_size], i))
                
            def process_refiner_chunk(chunk_data):
                chunk, start_idx = chunk_data
                kw_details = []
                for idx, data in enumerate(chunk):
                    s = data["silo"]
                    item = data["item"]
                    main_kw_text = s.main_keyword.keyword if s.main_keyword else ""
                    kw_details.append({
                        "id": idx,
                        "keyword": item.keyword,
                        "parent_intent": s.intent_name,
                        "parent_main_keyword": main_kw_text
                    })
                
                instruction = refinement_instruction.replace("{seed_keyword}", seed_keyword)
                prompt = f"""
Hãy phân tích danh sách từ khóa y khoa sau và gán nhóm (intent) cụ thể cho từng từ khóa.
Thông tin nhóm cha (parent_intent) và từ khóa chính của nhóm cha (parent_main_keyword) được cung cấp để làm ngữ cảnh.

Danh sách từ khóa cần phân tích:
{json.dumps(kw_details, ensure_ascii=False, indent=2)}
"""
                try:
                    from src.utils.api_helper import call_gemini_with_retry
                    response = call_gemini_with_retry(
                        silo_refiner.client,
                        silo_refiner.model_name,
                        prompt,
                        types.GenerateContentConfig(
                            system_instruction=instruction,
                            response_mime_type="application/json",
                            response_schema=types.Schema(
                                type=types.Type.ARRAY,
                                items=types.Schema(
                                    type=types.Type.OBJECT,
                                    properties={
                                        "id": types.Schema(type=types.Type.INTEGER),
                                        "keyword": types.Schema(type=types.Type.STRING),
                                        "refined_intents": types.Schema(
                                            type=types.Type.ARRAY,
                                            items=types.Schema(type=types.Type.STRING)
                                        )
                                    },
                                    required=["id", "keyword", "refined_intents"]
                                )
                            )
                        )
                    )
                    return (start_idx, json.loads(response.text))
                except Exception as chunk_exc:
                    print(f"   ⚠️ Lỗi ở nhóm refiner {start_idx + 1}-{min(start_idx + batch_size, len(global_refiner_uncached))}: {chunk_exc}")
                    return (start_idx, [])
                    
            ai_intent_map = {}
            total_chunks = len(chunks)
            completed_chunks = 0
            with ThreadPoolExecutor(max_workers=10) as executor:
                futures = {executor.submit(process_refiner_chunk, c_data): c_data[1] for c_data in chunks}
                for future in as_completed(futures):
                    start_idx, chunk_results = future.result()
                    chunk = global_refiner_uncached[start_idx : start_idx + batch_size]
                    
                    for res in chunk_results:
                        if 'id' in res and 'refined_intents' in res:
                            item_id = res['id']
                            if 0 <= item_id < len(chunk):
                                data = chunk[item_id]
                                key = (data["item"].keyword.lower().strip(), data["silo"].intent_name)
                                intents = [it.strip() for it in res['refined_intents'] if it.strip()]
                                if not intents:
                                    intents = [data["silo"].intent_name]
                                ai_intent_map[key] = intents
                                
                                # Ghi vào SQLite cache ngay lập tức để giữ tiến độ
                                context = f"{data['silo'].intent_name}:{refinement_instruction}"
                                silo_refiner.cache_manager.set(
                                    "refiner", seed_keyword, data["item"].keyword, {"refined_intents": intents}, context
                                )
                    completed_chunks += 1
                    print(f"   🔹 Đã phân tích ngữ nghĩa refiner: {completed_chunks}/{total_chunks} nhóm...", flush=True)
            print("   ✅ Đã phân tích và làm ấm bộ nhớ cache cho toàn bộ từ khóa refiner.", flush=True)
    except Exception as e:
        print(f"⚠️ Không thể thực hiện phân tích refiner song song toàn cục: {e}")
    # ---------------------------------------------------------------------------------

    final_silos = []
    total_clusters = len(topic_buckets)
    for idx, ((topic_name, spec_name), topic_items) in enumerate(topic_buckets.items(), 1):
        print(f"\n📂 [Cluster {idx}/{total_clusters}] Đang xử lý: '{topic_name}' - Chuyên khoa: '{spec_name}' ({len(topic_items)} từ khóa)...", flush=True)
        bucket_key = (topic_name, spec_name)
        initial_topic_silos = all_initial_silos.get(bucket_key)
        if initial_topic_silos is None:
            initial_topic_silos = silo_engine.build_silos(topic_items)
        # Bước 7: Phân tích ngữ nghĩa & nhân bản từ khóa trong cụm này (100% cache hit)
        final_topic_silos = silo_refiner.refine_silos(initial_topic_silos, seed_keyword)
        # Bước 7.5: Gộp các nhóm Intent đồng nghĩa trong cùng một cụm
        final_topic_silos = merge_similar_intents_in_cluster(final_topic_silos, ai_cleaner.embedder)
        final_silos.extend(final_topic_silos)
        
    print("\n✅ Đã hoàn thành xây dựng và tối ưu cấu trúc Silo theo từng Cụm.\n", flush=True)
    
    # 4. Xuất kết quả báo cáo theo định dạng gộp nhóm yêu cầu: STT | Group | Main Keyword | Search Volume | Minor Keyword | Semantic keyword | Topic | SubTopic | Chuyên khoa
    output_rows = []
    
    for idx, silo in enumerate(final_silos, 1):
        main_kw = silo.main_keyword.keyword if silo.main_keyword else ""
        vol = silo.main_keyword.search_volume if silo.main_keyword else 0
        minors_str = "\n".join([kw.keyword for kw in silo.minor_keywords])
        semantics_str = "\n".join([kw.keyword for kw in silo.semantic_keywords])
        
        output_rows.append({
            "STT": idx,
            "Group": clean_group_name(silo.intent_name),
            "Main Keyword": main_kw,
            "Search Volume": vol,
            "Minor Keyword": minors_str,
            "Semantic keyword": semantics_str,
            "Topic": silo.main_keyword.topic if silo.main_keyword else "",
            "SubTopic": silo.main_keyword.subtopic if silo.main_keyword else "",
            "Chuyên khoa": silo.main_keyword.specialization if silo.main_keyword else ""
        })
    df_output = pd.DataFrame(output_rows)
    # Ghi đè vào file output_new.csv và output.csv
    try:
        df_output.to_csv("output_new.csv", index=False, encoding="utf-8-sig")
        print(f"💾 Đã lưu kết quả thành công vào output_new.csv")
    except PermissionError:
        backup_name = f"output_new_{int(time.time())}.csv"
        try:
            df_output.to_csv(backup_name, index=False, encoding="utf-8-sig")
            print(f"⚠️ Cảnh báo: Không thể ghi đè file output_new.csv do đang bị khóa.")
            print(f"👉 Đã lưu dự phòng thành công vào file: {backup_name}")
        except Exception as e:
            print(f"❌ Lỗi: Không thể lưu file dự phòng {backup_name}: {e}")
        
    try:
        df_output.to_csv("output.csv", index=False, encoding="utf-8-sig")
        print(f"💾 Đã lưu kết quả thành công vào output.csv")
    except PermissionError:
        backup_name = f"output_{int(time.time())}.csv"
        try:
            df_output.to_csv(backup_name, index=False, encoding="utf-8-sig")
            print(f"⚠️ Cảnh báo: Không thể ghi đè file output.csv do đang bị khóa.")
            print(f"👉 Đã lưu dự phòng thành công vào file: {backup_name}")
        except Exception as e:
            print(f"❌ Lỗi: Không thể lưu file dự phòng {backup_name}: {e}")
    
    # 5. In báo cáo tổng quan ra màn hình
    print("====================================================================")
    print("📊 BÁO CÁO CẤU TRÚC SILO KEYWORD ĐÃ HOÀN THÀNH")
    print("====================================================================")
    print(f"Tổng số Silo được tạo: {len(final_silos)}")
    print(f"Kết quả chi tiết xuất ra file: {os.path.abspath('output_new.csv')}\n")
    
    for idx, silo in enumerate(final_silos, 1):
        print(f"Silo #{idx}: [Intent: {silo.intent_name}] (Tổng Vol: {silo.total_volume})")
        if silo.main_keyword:
            main_fixed = f" (Sửa từ '{silo.main_keyword.original_keyword}')" if silo.main_keyword.is_corrected else ""
            print(f" 🌟 Main: {silo.main_keyword.keyword}{main_fixed} [Vol: {silo.main_keyword.search_volume}]")
        if silo.minor_keywords:
            minors = ", ".join([f"'{m.keyword}'" for m in silo.minor_keywords])
            print(f"   └─ Minor KWs: {minors}")
        if silo.semantic_keywords:
            semantics = ", ".join([f"'{s.keyword}'" for s in silo.semantic_keywords])
            print(f"   └─ Semantic KWs: {semantics}")
        print("-" * 50)

if __name__ == "__main__":
    # Điểm chạy thử nghiệm mặc định
    execute_pure_ai_automation_flow(
        raw_data_csv="raw_keywords_data.csv",
        seed_keyword="bệnh dại"
    )
