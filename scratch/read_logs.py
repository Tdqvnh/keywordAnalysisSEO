import json
import os

log_path = r"C:\Users\Windows\.gemini\antigravity-ide\brain\2ffe83cc-c02c-4d11-93c7-ba70f988517b\.system_generated\logs\transcript.jsonl"

steps = []
with open(log_path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            steps.append(json.loads(line))
        except Exception as e:
            pass

with open("scratch/recent_log_messages.txt", "w", encoding="utf-8") as out:
    out.write(f"Total steps: {len(steps)}\n\n")
    for idx, step in enumerate(steps):
        step_type = step.get("type")
        source = step.get("source")
        content = step.get("content")
        tool_calls = step.get("tool_calls")
        
        # Write any step that contains user inputs or model responses or code changes
        if step_type in ["USER_INPUT", "PLANNER_RESPONSE"] or (tool_calls and any(tc.get("name") in ["replace_file_content", "write_to_file"] for tc in tool_calls)):
            out.write(f"Step {idx} | Source: {source} | Type: {step_type}\n")
            if content:
                out.write(f"Content:\n{content}\n")
            if tool_calls:
                out.write(f"Tool Calls:\n")
                for tc in tool_calls:
                    if tc.get("name") in ["replace_file_content", "write_to_file"]:
                        out.write(f"  - {tc.get('name')} -> {tc.get('args', {}).get('TargetFile')}\n")
            out.write("-" * 80 + "\n\n")
