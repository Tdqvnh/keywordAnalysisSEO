import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.stdout.reconfigure(encoding='utf-8')
load_dotenv()

def test_metadata(query: str):
    client = genai.Client()
    prompt = f"Tìm các URL kết quả tìm kiếm cho từ khóa: '{query}'"
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())]
        )
    )
    
    print("--- RESPONSE CLASS & ATTRS ---")
    print(type(response))
    
    # Check candidates and grounding metadata
    if response.candidates:
        candidate = response.candidates[0]
        print("Candidate attributes:", dir(candidate))
        if hasattr(candidate, 'grounding_metadata') and candidate.grounding_metadata:
            gm = candidate.grounding_metadata
            print("Grounding Metadata attributes:", dir(gm))
            if hasattr(gm, 'grounding_chunks') and gm.grounding_chunks:
                print("--- GROUNDING CHUNKS ---")
                for chunk in gm.grounding_chunks:
                    print("Chunk type:", type(chunk))
                    print("Chunk attributes:", dir(chunk))
                    if hasattr(chunk, 'web') and chunk.web:
                        print(f"  Web Title: {chunk.web.title}")
                        print(f"  Web URI: {chunk.web.uri}")
            else:
                print("No grounding chunks found.")
        else:
            print("No grounding_metadata attribute found on candidate.")
    else:
        print("No candidates found.")

if __name__ == "__main__":
    test_metadata("mẹ bầu bị đau dạ dày 3 tháng đầu")
