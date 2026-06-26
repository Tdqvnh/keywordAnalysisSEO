with open("raw_keywords_data.csv", "rb") as f:
    data = f.read(500)
    print("Binary content (first 500 bytes):")
    print(data)
