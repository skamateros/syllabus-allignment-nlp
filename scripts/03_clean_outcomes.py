import json
import pandas as pd

from config import PROCESSED_DIR

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--extraction", required=True, choices=['llm', 'heuristic'])
args = parser.parse_args()
extraction = args.extraction

extracted = pd.read_json( PROCESSED_DIR / extraction / "extracted_with_null.jsonl", lines=True)

removed = 0
with open(PROCESSED_DIR / extraction / "extracted.jsonl", "w", encoding="utf-8") as f:
    for _, row in extracted.iterrows():
        course_id = row["id"]
        outcomes = row["outcomes"]
        if not isinstance(outcomes, list) or len(outcomes) < 1:
            print(course_id)
            removed +=1
            continue
        else:
            f.write(json.dumps({"id":course_id, "outcomes":outcomes}, ensure_ascii=False) + "\n")

print(f"Removed {removed} courses.")
