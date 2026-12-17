import json
import pandas as pd

extracted = pd.read_json('../data/processed/extracted_with_null.jsonl', lines=True)

removed = 0
with open("../data/processed/extracted.jsonl", "w", encoding="utf-8") as f:
    for _, row in extracted.iterrows():
        course_id = row["id"]
        outcomes = row["outcomes"]
        if not outcomes:
            print(course_id)
            removed +=1
            continue
        else:
            f.write(json.dumps({"id":course_id, "outcomes":outcomes}, ensure_ascii=False) + "\n")

print(f"Removed {removed} courses.")
