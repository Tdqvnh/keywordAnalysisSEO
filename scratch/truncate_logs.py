with open("scratch/recent_log_messages.txt", "r", encoding="utf-8") as f:
    content = f.read()

# Get the last 8000 characters
truncated = content[-8000:]
with open("scratch/recent_truncated.txt", "w", encoding="utf-8") as out:
    out.write(truncated)
