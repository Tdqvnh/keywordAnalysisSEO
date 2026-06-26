import time
from dotenv import load_dotenv
load_dotenv()

from google import genai

client = genai.Client()
print("Sending test request...")
start = time.time()
try:
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Hello, this is a test."
    )
    print("Response time:", time.time() - start)
    print("Response text:", response.text.strip())
except Exception as e:
    print("Error:", e)
