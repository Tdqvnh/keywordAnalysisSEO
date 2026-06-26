import pandas as pd
import sys

# Configure stdout to avoid Unicode encoding errors on Windows console
sys.stdout.reconfigure(encoding='utf-8')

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

# Read output.csv
df = pd.read_csv("output.csv")

# Print some stats before
print(f"Before cleaning - Unique groups: {df['Group'].nunique()}")

# Apply cleaning
df['Group'] = df['Group'].apply(clean_group_name)

# Print some stats after
print(f"After cleaning - Unique groups: {df['Group'].nunique()}")

# Verify length of group names
long_groups = [g for g in df['Group'].unique() if len(str(g).split()) > 3 or len(str(g).split()) < 2]
print(f"Number of groups NOT having 2-3 words after cleaning: {len(long_groups)}")

# Write to output.csv
df.to_csv("output.csv", index=False, encoding="utf-8-sig")
print("Saved cleaned data to output.csv")
