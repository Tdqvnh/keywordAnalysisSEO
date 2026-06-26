import json
import os
import sys

conversations = [
    "2ffe83cc-c02c-4d11-93c7-ba70f988517b",
    "bb21fe72-3470-427e-a9b6-7241950dd274"
]

out_lines = []

for cid in conversations:
    log_path = f"C:\\Users\\Windows\\.gemini\\antigravity-ide\\brain\\{cid}\\.system_generated\\logs\\transcript.jsonl"
    if not os.path.exists(log_path):
        out_lines.append(f"Log not found for {cid}")
        continue
    out_lines.append(f"\n=== Log: {cid} ===")
    with open(log_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            try:
                step = json.loads(line)
                if step.get("type") == "USER_INPUT":
                    content = step.get("content", "")
                    start_tag = "<USER_REQUEST>"
                    end_tag = "</USER_REQUEST>"
                    if start_tag in content and end_tag in content:
                        req = content.split(start_tag)[1].split(end_tag)[0].strip()
                    else:
                        req = content.strip()
                    out_lines.append(f"  Step {idx}: {req}")
            except Exception as e:
                out_lines.append(f"  Error at step {idx}: {e}")

with open("scratch/search_results.txt", "w", encoding="utf-8") as f_out:
    f_out.write("\n".join(out_lines))

print("Results written to scratch/search_results.txt")
