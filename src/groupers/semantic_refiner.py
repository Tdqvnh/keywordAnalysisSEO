import json
import os
from typing import List, Dict
from google import genai
from google.genai import types
from src.models.schemas import KeywordItem, IntentGroup
from src.utils.cache_manager import APICacheManager
from src.utils.api_helper import call_gemini_with_retry

class PureAISemanticRefiner:
    def __init__(self):
        self.client = genai.Client()
        self.model_name = "gemini-2.5-flash"
        self.cache_manager = APICacheManager()
        
        # Đọc prompt chi tiết từ thư mục templates
        prompt_path = os.path.join("templates", "refinement_prompt.txt")
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.refinement_instruction = f.read()

    def refine_silos(self, silos: List[IntentGroup], seed_kw: str) -> List[IntentGroup]:
        print("🧠 [Bước 7] Trạm AI Refiner: Đào sâu Semantic Keywords để phát hiện Intent mới & phân loại Scale...")
        
        refined_pool: List[KeywordItem] = []
        batch_size = 100
        
        # 1. Thu thập tất cả các main_keywords vào pool trước (luôn được giữ lại ở intent gốc)
        for silo in silos:
            if silo.main_keyword:
                kw = silo.main_keyword
                kw.refined_intent = silo.intent_name
                kw.keyword_role = None
                refined_pool.append(kw)
        
        # 2. Thu thập toàn bộ các semantic/minor keywords trên tất cả các silo để lọc cache
        parent_map = {}  # (keyword_text_lower, parent_intent_name) -> { "item": KeywordItem, "silo": IntentGroup }
        
        for silo in silos:
            semantic_kws = silo.minor_keywords + silo.semantic_keywords
            for item in semantic_kws:
                key = (item.keyword.lower().strip(), silo.intent_name)
                parent_map[key] = {"item": item, "silo": silo}
        
        # 3. Phân loại cached và uncached toàn cục
        cached_results = {} # (keyword_text_lower, parent_intent_name) -> refined_intents
        uncached_list = [] # List of dict: { "item": KeywordItem, "silo": silo }
        
        for (kw_text_lower, parent_intent), data in parent_map.items():
            context = f"{parent_intent}:{self.refinement_instruction}"
            cached_val = self.cache_manager.get("refiner", seed_kw, data["item"].keyword, context)
            if cached_val:
                cached_results[(kw_text_lower, parent_intent)] = cached_val.get("refined_intents", [parent_intent])
            else:
                uncached_list.append(data)
                
        if cached_results:
            print(f"   💾 [Cache Hit] Refiner Toàn Cục: Tìm thấy {len(cached_results)}/{len(parent_map)} từ khóa trong cache.")
            
        # 4. Xử lý các từ khóa chưa có cache bằng luồng song song (Batch Size = 100, Concurrency = 10)
        if uncached_list:
            print(f"   🤖 [API Call] Refiner Toàn Cục: Cần gọi Gemini API phân tích {len(uncached_list)} từ khóa mới...")
            
            # Chia nhóm 100 từ khóa
            chunks = []
            for i in range(0, len(uncached_list), batch_size):
                chunks.append((uncached_list[i:i+batch_size], i))
                
            def process_refiner_chunk(chunk_data):
                chunk, start_idx = chunk_data
                print(f"   🤖 [Thread] Đang phân tích nhóm từ khóa mới {start_idx + 1} đến {min(start_idx + batch_size, len(uncached_list))}...")
                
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
                
                instruction = self.refinement_instruction.replace(
                    "{seed_keyword}", seed_kw
                )
                
                prompt = f"""
Hãy phân tích danh sách từ khóa y khoa sau và gán nhóm (intent) cụ thể cho từng từ khóa.
Thông tin nhóm cha (parent_intent) và từ khóa chính của nhóm cha (parent_main_keyword) được cung cấp để làm ngữ cảnh.

Danh sách từ khóa cần phân tích:
{json.dumps(kw_details, ensure_ascii=False, indent=2)}
"""
                try:
                    response = call_gemini_with_retry(
                        self.client,
                        self.model_name,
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
                    print(f"   ⚠️ Lỗi ở nhóm {start_idx + 1}-{min(start_idx + batch_size, len(uncached_list))}: {chunk_exc}")
                    return (start_idx, [])
            
            from concurrent.futures import ThreadPoolExecutor, as_completed
            ai_intent_map = {}
            
            with ThreadPoolExecutor(max_workers=10) as executor:
                futures = {executor.submit(process_refiner_chunk, c_data): c_data[1] for c_data in chunks}
                for future in as_completed(futures):
                    start_idx, chunk_results = future.result()
                    chunk = uncached_list[start_idx : start_idx + batch_size]
                    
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
                                
            # Ghi vào SQLite cache tuần tự trên luồng chính
            for key, intents in ai_intent_map.items():
                kw_text, parent_intent = key
                context = f"{parent_intent}:{self.refinement_instruction}"
                self.cache_manager.set(
                    "refiner", seed_kw, kw_text, {"refined_intents": intents}, context
                )
                
            # Phân bổ các từ khóa vừa phân tích vào refined_pool
            for data in uncached_list:
                key = (data["item"].keyword.lower().strip(), data["silo"].intent_name)
                intents = ai_intent_map.get(key, [data["silo"].intent_name])
                for intent in intents:
                    item_clone = data["item"].model_copy()
                    item_clone.refined_intent = intent
                    item_clone.keyword_role = None
                    refined_pool.append(item_clone)
                    
        # 5. Phân bổ các từ khóa đã được cache vào refined_pool
        for key, intents in cached_results.items():
            kw_text_lower, parent_intent = key
            data = parent_map[key]
            for intent in intents:
                item_clone = data["item"].model_copy()
                item_clone.refined_intent = intent
                item_clone.keyword_role = None
                refined_pool.append(item_clone)

        # Bước 2: Tái cấu trúc (Rebuild) lại toàn bộ Silo dựa trên refined_intent
        intent_buckets: Dict[str, List[KeywordItem]] = {}
        for item in refined_pool:
            intent = item.refined_intent or "Thông tin chung"
            if intent not in intent_buckets:
                intent_buckets[intent] = []
            intent_buckets[intent].append(item)
            
        final_silo_groups: List[IntentGroup] = []
        
        for intent_name, bucket_items in intent_buckets.items():
            if not bucket_items:
                continue
                
            # Sắp xếp các từ khóa trong Silo theo tiêu chuẩn: Volume giảm dần, độ dài từ khóa tăng dần
            bucket_items.sort(key=lambda x: (-x.search_volume, len(x.keyword)))
            
            group = IntentGroup(intent_name=intent_name)
            
            # 1. Phân bổ Main Keyword (từ khóa có Volume lớn nhất)
            main_kw = bucket_items[0]
            main_kw.keyword_role = "Main Keyword"
            main_kw.subtopic = ""          # Từ khóa chính không cần subtopic
            main_kw.keyword_scale = None    # Từ khóa chính không cần scale
            group.main_keyword = main_kw
            group.total_volume += main_kw.search_volume
            
            # Lọc chống trùng lặp từ khóa trong cùng một Silo
            filtered_remaining = []
            for item in bucket_items[1:]:
                if item.keyword.lower().strip() == main_kw.keyword.lower().strip():
                    continue
                filtered_remaining.append(item)
                
            # 2. Phân bổ Minor Keywords (tối đa 5 từ khóa tiếp theo)
            num_minors = min(5, len(filtered_remaining))
            for i in range(num_minors):
                minor_kw = filtered_remaining[i]
                minor_kw.keyword_role = "Minor Keyword"
                minor_kw.subtopic = ""          # Từ khóa phụ không cần subtopic
                minor_kw.keyword_scale = None    # Từ khóa phụ không cần scale
                group.minor_keywords.append(minor_kw)
                group.total_volume += minor_kw.search_volume
                
            # 3. Phân bổ Semantic Keywords (toàn bộ các từ khóa còn lại)
            for i in range(num_minors, len(filtered_remaining)):
                semantic_kw = filtered_remaining[i]
                semantic_kw.keyword_role = "Semantic Keyword"
                
                # Phân loại quy mô từ khóa (Keyword Scale) dựa trên volume
                vol = semantic_kw.search_volume
                if vol < 300:
                    semantic_kw.keyword_scale = "Long-tail (Nhóm ngách)"
                else: #vol > 300:
                    semantic_kw.keyword_scale = "Short-tail (Phổ biến)"
                    
                group.semantic_keywords.append(semantic_kw)
                group.total_volume += semantic_kw.search_volume
                
            final_silo_groups.append(group)
            
        print(f"✅ Đã hoàn thành tái cấu trúc Silo. Tổng số Silo sau tối ưu: {len(final_silo_groups)}\n")
        return final_silo_groups
