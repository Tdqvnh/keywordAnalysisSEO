import json
import os
from google import genai
from google.genai import types
from typing import List
from src.models.schemas import KeywordItem
from src.utils.cache_manager import APICacheManager
from src.utils.api_helper import call_gemini_with_retry

class PureAIDynamicTagger:
    def __init__(self):
        self.client = genai.Client()
        self.model_name = "gemini-2.5-flash"
        self.cache_manager = APICacheManager()
        
        # Đọc prompt chi tiết từ thư mục templates
        prompt_path = os.path.join("templates", "intent_prompt.txt")
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.system_instruction = f.read()

    def process_tagging(self, items: List[KeywordItem], seed_kw: str) -> List[KeywordItem]:
        print("🏷️ [Bước 3, 4, 5] Trạm AI Tagger: Gemini Agent tự tạo lập cấu trúc Phân lớp & Intent...")
        
        # Phân loại các từ khóa đã được lưu cache và chưa được lưu cache
        uncached_items = []
        cached_count = 0
        
        for item in items:
            cached_val = self.cache_manager.get("tagger", seed_kw, item.keyword, self.system_instruction)
            if cached_val:
                item.topic = cached_val.get('topic')
                item.specialization = cached_val.get('specialization')
                item.subtopic = cached_val.get('subtopic')
                item.search_intents = cached_val.get('search_intents', [])
                if item.search_intents:
                    item.search_intent = item.search_intents[0]
                else:
                    item.search_intent = "Thông tin chung"
                    item.search_intents = ["Thông tin chung"]
                cached_count += 1
            else:
                uncached_items.append(item)
                
        if cached_count > 0:
            print(f"   💾 [Cache Hit]: Tìm thấy {cached_count}/{len(items)} từ khóa đã phân tích trong cache.")
            
        if uncached_items:
            print(f"   🤖 [API Call]: Cần gọi Gemini API phân tích cho {len(uncached_items)} từ khóa mới...")
            batch_size = 100
            ai_map = {}
            
            # Chia thành các nhóm
            chunks = []
            for i in range(0, len(uncached_items), batch_size):
                chunks.append((uncached_items[i:i+batch_size], i))
                
            def process_chunk(chunk_data):
                chunk, start_idx = chunk_data
                chunk_keywords = [item.keyword for item in chunk]
                print(f"   🤖 [Thread] Đang gửi song song nhóm từ khóa mới {start_idx + 1} đến {min(start_idx + batch_size, len(uncached_items))}...")
                
                prompt = f"Seed Keyword Gốc: '{seed_kw}'. Hãy cấu trúc danh sách từ khóa sau sang JSON: {chunk_keywords}"
                
                try:
                    response = call_gemini_with_retry(
                        self.client,
                        self.model_name,
                        prompt,
                        types.GenerateContentConfig(
                            system_instruction=self.system_instruction.format(seed_keyword=seed_kw),
                            response_mime_type="application/json",
                            response_schema=types.Schema(
                                type=types.Type.ARRAY,
                                items=types.Schema(
                                    type=types.Type.OBJECT,
                                    properties={
                                        "keyword": types.Schema(type=types.Type.STRING),
                                        "topic": types.Schema(type=types.Type.STRING),
                                        "specialization": types.Schema(type=types.Type.STRING),
                                        "subtopic": types.Schema(type=types.Type.STRING),
                                        "search_intents": types.Schema(
                                            type=types.Type.ARRAY,
                                            items=types.Schema(type=types.Type.STRING)
                                        ),
                                    },
                                    required=["keyword", "topic", "specialization", "subtopic", "search_intents"]
                                )
                            )
                        )
                    )
                    return json.loads(response.text)
                except Exception as chunk_exc:
                    print(f"   ⚠️ Lỗi ở nhóm {start_idx + 1}-{min(start_idx + batch_size, len(uncached_items))}: {chunk_exc}")
                    return []

            from concurrent.futures import ThreadPoolExecutor, as_completed
            # Chạy song song tối đa 10 threads để tăng tốc độ kết nối đồng thời
            with ThreadPoolExecutor(max_workers=10) as executor:
                futures = {executor.submit(process_chunk, c_data): c_data[1] for c_data in chunks}
                for future in as_completed(futures):
                    chunk_results = future.result()
                    for res in chunk_results:
                        if 'keyword' in res:
                            key = res['keyword'].lower().strip()
                            ai_map[key] = res
            
            # Ghi vào SQLite cache tuần tự trên luồng chính để tránh xung đột ghi DB
            for res in ai_map.values():
                self.cache_manager.set("tagger", seed_kw, res['keyword'], res, self.system_instruction)
            
            # Áp kết quả thu được cho các từ khóa chưa được cache
            for item in uncached_items:
                clean_key = item.keyword.lower().strip()
                if clean_key in ai_map:
                    res = ai_map[clean_key]
                    item.topic = res.get('topic', seed_kw)
                    item.specialization = res.get('specialization', "Tiêu hóa")
                    item.subtopic = res.get('subtopic', "Tổng hợp thông tin")
                    item.search_intents = res.get('search_intents', ["Thông tin chung"])
                    if item.search_intents:
                        item.search_intent = item.search_intents[0]
                    else:
                        item.search_intent = "Thông tin chung"
                        item.search_intents = ["Thông tin chung"]
                else:
                    item.topic = seed_kw
                    item.specialization = "Tiêu hóa"
                    item.subtopic = "Tổng hợp thông tin"
                    item.search_intents = ["Thông tin chung"]
                    item.search_intent = "Thông tin chung"
                    
        return items