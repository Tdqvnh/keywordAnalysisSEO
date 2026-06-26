import json
import os

log_path = r"C:\Users\Windows\.gemini\antigravity-ide\brain\2ffe83cc-c02c-4d11-93c7-ba70f988517b\.system_generated\logs\transcript.jsonl"

steps_to_find = [521, 523, 623, 627]
found = {}

with open(log_path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            step = json.loads(line)
            step_idx = step.get("step_index")
            if step_idx in steps_to_find:
                tool_calls = step.get("tool_calls", [])
                for tc in tool_calls:
                    name = tc.get("name")
                    if name in ["replace_file_content", "write_to_file", "multi_replace_file_content"]:
                        found[step_idx] = {
                            "file": tc.get("args", {}).get("TargetFile"),
                            "content": tc.get("args", {}).get("ReplacementContent") or tc.get("args", {}).get("CodeContent") or tc.get("args", {}).get("ReplacementChunks")
                        }
        except Exception as e:
            pass

with open("scratch/step_contents.txt", "w", encoding="utf-8") as out:
    for step_idx in sorted(found.keys()):
        out.write(f"=== Step {step_idx} ===\n")
        out.write(f"File: {found[step_idx]['file']}\n")
        out.write(f"Content:\n{found[step_idx]['content']}\n")
        out.write("=" * 80 + "\n\n")
