import time
import random

def call_gemini_with_retry(client, model, contents, config, max_retries=5, initial_backoff=1.0):
    for i in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config
            )
            return response
        except Exception as e:
            err_msg = str(e).lower()
            # Handle rate limit, quota, and transient/overloaded server errors
            if any(term in err_msg for term in ["503", "429", "resource_exhausted", "resource exhausted", "request limit", "rate limit", "overloaded", "quota"]):
                wait_time = (initial_backoff * (2 ** i)) + random.uniform(0.1, 0.5)
                print(f"      [Warning] Gemini API busy/overloaded (attempt {i+1}/{max_retries}). Retrying in {wait_time:.2f} seconds... Error: {e}")
                time.sleep(wait_time)
            else:
                raise e
    raise Exception("Max retries exceeded for Gemini API call due to rate limiting/overload.")
