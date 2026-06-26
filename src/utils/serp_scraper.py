import urllib.request
import urllib.parse
import time
import random
import json
import os
from bs4 import BeautifulSoup
from typing import List, Tuple

def get_serpapi_search_urls(query: str, api_key: str) -> List[str]:
    """
    Sử dụng SerpApi để cào kết quả tìm kiếm tự nhiên của Google.
    """
    encoded_query = urllib.parse.quote_plus(query)
    url = f"https://serpapi.com/search.json?q={encoded_query}&api_key={api_key}&engine=google&hl=vi&gl=vn"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode('utf-8'))
            organic_results = data.get('organic_results', [])
            links = []
            for result in organic_results:
                link = result.get('link')
                if link and link.startswith('http') and link not in links:
                    links.append(link)
            return links[:10]
    except Exception as e:
        print(f"      ⚠️ Lỗi khi gọi SerpApi: {e}")
        return []

def get_ddg_search_urls(query: str) -> List[str]:
    """
    Sử dụng DuckDuckGo Lite để cào kết quả tìm kiếm thực tế nhằm tránh bị chặn IP và CAPTCHA.
    Trả về danh sách URL trực tiếp của các trang đích thực tế.
    """
    url = 'https://lite.duckduckgo.com/lite/'
    data = urllib.parse.urlencode({'q': query}).encode('utf-8')
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Content-Type': 'application/x-www-form-urlencoded'
    }
    try:
        req = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as res:
            html = res.read().decode('utf-8')
            soup = BeautifulSoup(html, 'html.parser')
            links = []
            for a in soup.find_all('a'):
                href = a.get('href', '')
                if 'uddg=' in href:
                    actual = urllib.parse.unquote(href.split('uddg=')[1].split('&')[0])
                    if actual.startswith('http') and actual not in links:
                        links.append(actual)
                elif href.startswith('http') and not any(x in href for x in ['duckduckgo.com', 'google.com']):
                    if href not in links:
                        links.append(href)
            return links[:10]
    except Exception as e:
        print(f"      ⚠️ Lỗi khi cào DuckDuckGo Lite: {e}")
        return []

def get_google_search_urls_ai_fallback(query: str) -> List[str]:
    """
    Sử dụng Gemini kết hợp Google Search Grounding để lấy kết quả tìm kiếm thực tế của Google.
    """
    try:
        from google import genai
        from google.genai import types
        import re
        
        client = genai.Client()
        prompt = f"""
Sử dụng công cụ tìm kiếm Google Search được cung cấp để tìm danh sách Top 10 URL kết quả tìm kiếm tự nhiên thực tế (organic URLs) đang hoạt động thực sự trên Google Việt Nam cho từ khóa: "{query}".

Yêu cầu nghiêm ngặt:
- Bạn BẮT BUỘC phải dùng Google Search để lấy các đường link thật đang hoạt động, không tự tạo, không tự giả lập.
- Chỉ trả về danh sách các đường link (URL) thật, mỗi URL trên một dòng mới.
- Không thêm bất kỳ lời giải thích, tiêu đề, số thứ tự, hay markdown nào khác.
"""
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())]
            )
        )
        text = response.text
        urls = re.findall(r'https?://[^\s]+', text)
        cleaned_urls = []
        for url in urls:
            url = re.sub(r'[\'")\],;.*]+$', '', url)
            if url.startswith("http") and url not in cleaned_urls:
                cleaned_urls.append(url)
        return cleaned_urls[:10]
    except Exception as e:
        print(f"      ⚠️ Lỗi khi gọi Gemini AI Search Grounding: {e}")
        return []

def get_google_search_urls(query: str) -> List[str]:
    """
    Cào kết quả tìm kiếm thực tế (Thử cào qua SerpApi đầu tiên nếu có Key, sau đó DDG Lite, sau đó Google trực tiếp, cuối cùng fallback sang Gemini Grounding).
    """
    # 1. Thử qua SerpApi trước tiên
    serpapi_key = os.getenv("SERPAPI_API_KEY")
    if serpapi_key and serpapi_key.strip():
        print(f"   🔎 [SerpApi] Đang tìm kiếm kết quả cho từ khóa: '{query}'...")
        serp_links = get_serpapi_search_urls(query, serpapi_key.strip())
        if len(serp_links) >= 3:
            return serp_links

    # 2. Thử qua DuckDuckGo Lite
    print(f"   🔎 [DDG Lite] Đang cào kết quả cho từ khóa: '{query}'...")
    ddg_links = get_ddg_search_urls(query)
    if len(ddg_links) >= 3:
        return ddg_links

    # 3. Nếu DDG Lite thất bại, thử cào Google trực tiếp
    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
    ]
    
    headers = {
        "User-Agent": random.choice(user_agents),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "vi-VN,vi;q=0.9"
    }
    
    encoded_query = urllib.parse.quote_plus(query)
    url = f"https://www.google.com/search?q={encoded_query}&num=15&hl=vi"
    
    html = ""
    is_blocked = False
    
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            raw_data = response.read()
            charset = response.headers.get_content_charset() or 'utf-8'
            try:
                html = raw_data.decode(charset)
            except Exception:
                html = raw_data.decode('latin-1')
            
            if "sorry/index" in response.geturl() or "sorry/index" in html or len(html) < 8000:
                is_blocked = True
    except Exception:
        is_blocked = True
        
    raw_links = []
    if not is_blocked and html:
        soup = BeautifulSoup(html, 'html.parser')
        for a in soup.find_all('a', href=True):
            href = a['href']
            
            if any(x in href for x in ["google.com", "google.com.vn", "webcache.googleusercontent.com", "youtube.com", "facebook.com", "twitter.com", "pinterest.com", "linkedin.com"]):
                continue
                
            if href.startswith('/url?q='):
                parsed = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                if 'q' in parsed:
                    actual_url = parsed['q'][0]
                    if actual_url.startswith('http') and actual_url not in raw_links:
                        raw_links.append(actual_url)
            elif href.startswith('http') and href not in raw_links:
                raw_links.append(href)
                
    if len(raw_links) >= 3:
        return raw_links[:10]
        
    # 4. Nếu cả hai thất bại, kích hoạt Gemini Grounding để lấy link thật
    print(f"   ⚠️ Phát hiện Google và DDG chặn IP. Kích hoạt Gemini AI Search Grounding để lấy URL thực tế...")
    return get_google_search_urls_ai_fallback(query)

def filter_noise_urls(urls: List[str], noise_domains: List[str]) -> List[Tuple[int, str]]:
    """
    Loại bỏ nhiễu từ các đối thủ lớn nếu thứ hạng thấp hơn top 5 (vị trí từ thứ 6 đến 10).
    Trả về danh sách các tuple (thứ hạng_gốc, url_đã_lọc).
    """
    filtered_results = []
    for idx, url in enumerate(urls, 1):
        parsed_url = urllib.parse.urlparse(url)
        domain = parsed_url.netloc.lower().replace("www.", "")
        
        # Phát hiện nếu thuộc các tên miền đối thủ lớn
        is_noise_domain = any(nd in domain for nd in noise_domains)
        
        # Quy tắc: nếu là đối thủ lớn VÀ thứ hạng thấp hơn top 5 (vị trí 6-10) -> Loại bỏ
        if is_noise_domain and idx > 5:
            continue
            
        filtered_results.append((idx, url))
        
    return filtered_results
