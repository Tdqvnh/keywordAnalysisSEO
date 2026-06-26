from typing import List, Dict
import os
from google import genai
from google.genai import types
from src.models.schemas import KeywordItem, IntentGroup
from src.utils.cache_manager import APICacheManager

class PureAISiloEngine:
    def __init__(self):
        self.client = genai.Client()
        self.model_name = "gemini-2.5-flash"
        self.cache_manager = APICacheManager()
        
        # Đọc prompt sửa lỗi chính tả từ thư mục templates
        prompt_path = os.path.join("templates", "spelling_prompt.txt")
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.spelling_instruction = f.read()

    def _fix_main_keyword_spelling(self, raw_keyword: str) -> str:
        """Sử dụng trí tuệ của LLM để sửa lỗi chính tả thời gian thực, bẻ gãy từ điển gõ tay"""
        # Kiểm tra cache trước
        cached_val = self.cache_manager.get("spelling", "", raw_keyword, self.spelling_instruction)
        if cached_val:
            return cached_val.get("fixed_keyword", raw_keyword)
            
        try:
            from src.utils.api_helper import call_gemini_with_retry
            response = call_gemini_with_retry(
                self.client,
                self.model_name,
                f"Từ khóa cần kiểm tra: '{raw_keyword}'",
                types.GenerateContentConfig(
                    system_instruction=self.spelling_instruction,
                    temperature=0.0 # Ép mô hình chạy chính xác tuyệt đối, không sáng tạo
                )
            )
            fixed_keyword = response.text.strip().replace('"', '').replace("'", "")
            # Lưu vào cache
            self.cache_manager.set("spelling", "", raw_keyword, {"fixed_keyword": fixed_keyword}, self.spelling_instruction)
            return fixed_keyword
        except Exception as e:
            print(f"   ⚠️ Lỗi sửa chính tả bằng LLM cho '{raw_keyword}': {e}")
            return raw_keyword

    def build_silo_structures(self, items: List[KeywordItem]) -> List[IntentGroup]:
        print("👑 [Bước 6] Trạm Silo Engine: Phân chia chức vụ & Sửa lỗi chính tả bằng AI đầu cuối...")
        
        # Gom nhóm từ khóa vào các rổ Intent động do AI sinh ra ở bước trước
        intent_buckets: Dict[str, List[KeywordItem]] = {}
        for item in items:
            intents = item.search_intents if item.search_intents else [item.search_intent or "Thông tin chung"]
            if not item.subtopic or not item.subtopic.strip():
                item.subtopic = "Tổng hợp thông tin"
                
            for intent in intents:
                intent = intent.strip()
                if not intent:
                    intent = "Thông tin chung"
                if intent not in intent_buckets:
                    intent_buckets[intent] = []
                
                # Clone item để tránh việc các silo ghi đè keyword_role của nhau
                if hasattr(item, 'model_copy'):
                    item_clone = item.model_copy()
                else:
                    item_clone = item.copy()
                
                item_clone.search_intent = intent
                intent_buckets[intent].append(item_clone)
            
        final_silo_groups: List[IntentGroup] = []
        
        for intent_name, bucket_items in intent_buckets.items():
            if not bucket_items:
                continue
                
            # Tiêu chuẩn sắp xếp chuẩn Production: Volume cao nhất lên đầu, trùng Vol thì từ nào ngắn xếp trước
            bucket_items.sort(key=lambda x: (-x.search_volume, len(x.keyword)))
            
            group = IntentGroup(intent_name=intent_name)
            
            # --- 1. XỬ LÝ VÀ SỬA LỖI CHÍNH TẢ CHO MAIN KEYWORD BẰNG AI ---
            potential_main = bucket_items[0]
            ai_fixed_text = self._fix_main_keyword_spelling(potential_main.keyword)
            
            # Nếu mặt chữ do AI nhả về khác từ thô ban đầu -> Xác nhận từ cũ sai chính tả và cập nhật nhãn
            if ai_fixed_text.lower().strip() != potential_main.keyword.lower().strip():
                potential_main.original_keyword = potential_main.keyword
                potential_main.keyword = ai_fixed_text
                potential_main.is_corrected = True
                print(f"   🔧 [AI Spell Fixed]: Phát hiện từ lực lượng nòng cốt viết sai: '{potential_main.original_keyword}' -> Tự động sửa về: '{potential_main.keyword}'")
                
            potential_main.keyword_role = "Main Keyword"
            group.main_keyword = potential_main
            group.total_volume += potential_main.search_volume
            
            # LỌC TRÙNG TUYỆT ĐỐI BƯỚC CUỐI:
            # Nếu có "từ khóa đúng chính tả" đã nằm sẵn trong data trùng khớp với từ Main vừa được sửa chuẩn -> XÓA LUÔN CHỐNG TRÙNG
            filtered_remaining_pool = []
            for item in bucket_items[1:]:
                if item.keyword.lower().strip() == group.main_keyword.keyword.lower().strip():
                    continue
                filtered_remaining_pool.append(item)
                
            # --- 2. PHÂN BỔ MINOR KEYWORD (2-5 từ tiếp theo) ---
            num_minors = min(5, len(filtered_remaining_pool))
            for i in range(num_minors):
                minor_kw = filtered_remaining_pool[i]
                minor_kw.keyword_role = "Minor Keyword"
                group.minor_keywords.append(minor_kw)
                group.total_volume += minor_kw.search_volume
                
            # --- 3. PHÂN BỔ SEMANTIC KEYWORD (Toàn bộ phần còn lại) ---
            for i in range(num_minors, len(filtered_remaining_pool)):
                semantic_kw = filtered_remaining_pool[i]
                semantic_kw.keyword_role = "Semantic Keyword"
                group.semantic_keywords.append(semantic_kw)
                group.total_volume += semantic_kw.search_volume
                
            final_silo_groups.append(group)
            
        return final_silo_groups

    def build_silos(self, items: List[KeywordItem]) -> List[IntentGroup]:
        return self.build_silo_structures(items)