import json
import os

log_path = r"C:\Users\Windows\.gemini\antigravity-ide\brain\2ffe83cc-c02c-4d11-93c7-ba70f988517b\.system_generated\logs\transcript.jsonl"

edits = []
with open(log_path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            step = json.loads(line)
            tool_calls = step.get("tool_calls", [])
            for tc in tool_calls:
                name = tc.get("name")
                if name in ["replace_file_content", "write_to_file", "multi_replace_file_content"]:
                    args = tc.get("args", {})
                    target = args.get("TargetFile")
                    # ignore scratch files
                    if target and "scratch" not in target:
                        edits.append({
                            "step_index": step.get("step_index"),
                            "tool": name,
                            "file": target,
                            "instruction": args.get("Instruction") or args.get("Description"),
                            "content": args.get("ReplacementContent") or args.get("CodeContent") or args.get("ReplacementChunks")
                        })
        except Exception as e:
            pass

with open("scratch/code_edits.txt", "w", encoding="utf-8") as out:
    out.write(f"Total non-scratch edits found: {len(edits)}\n\n")
    for edit in edits:
        out.write(f"Step: {edit['step_index']} | Tool: {edit['tool']} | File: {edit['file']}\n")
        out.write(f"Description/Instruction: {edit['instruction']}\n")
        out.write(f"Content (snippet):\n{str(edit['content'])[:500]}\n")
        out.write("=" * 80 + "\n\n")
