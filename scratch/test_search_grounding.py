import os
import sys
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.stdout.reconfigure(encoding='utf-8')
load_dotenv()

def test_grounding(query: str):
    print(f"🔍 Testing Google Search Grounding for: '{query}'...")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ GEMINI_API_KEY not found in environment!")
        return

    client = genai.Client()
    prompt = f"""
Sử dụng công cụ tìm kiếm Google Search được cung cấp để tìm các URL kết quả tìm kiếm tự nhiên thực tế (organic URLs) đang hoạt động thực sự trên Google Việt Nam cho từ khóa: "{query}".

Yêu cầu nghiêm ngặt:
- Bạn BẮT BUỘC phải dùng Google Search để lấy các đường link thật đang hoạt động, không tự tạo, không tự giả lập.
- Chỉ trả về danh sách các đường link (URL) thật, mỗi URL trên một dòng mới.
- Không thêm bất kỳ lời giải thích, tiêu đề, số thứ tự, hay markdown nào khác.
"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())]
            )
        )
        text = response.text
        print("📄 Raw Response from Gemini:")
        print(text)
        
        # Trích xuất toàn bộ URLs từ response.text
        urls = re.findall(r'https?://[^\s]+', text)
        # Làm sạch các URL (loại bỏ dấu ngoặc đơn, ngoặc kép, dấu phẩy thừa ở cuối nếu có)
        cleaned_urls = []
        for url in urls:
            # Loại bỏ ký tự không hợp lệ ở cuối URL
            url = re.sub(r'[\'")\],;.*]+$', '', url)
            if url.startswith("http") and url not in cleaned_urls:
                cleaned_urls.append(url)
                
        print("✅ Extracted URLs:")
        for idx, url in enumerate(cleaned_urls, 1):
            print(f"  {idx}. {url}")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_grounding("mẹ bầu bị đau dạ dày 3 tháng đầu")
