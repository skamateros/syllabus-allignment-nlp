import re
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from config import *

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--extraction", required=True, choices=['llm', 'heuristic'])
args = parser.parse_args()
extraction = args.extraction

THRESHOLD = 85  # fuzzy score (0-100) needed to count an outcome as "fuzzy" instead of "missing"

extracted = pd.read_json(PROCESSED_DIR / extraction / "extracted.jsonl", lines=True, dtype={"id": str})
df = pd.read_csv(INTERIM_DIR / "SU_filtered.csv", delimiter=";", dtype={"identifier": str})
OUTPUT_PATH = REPORTS_DIR / f"{extraction}_validation_report.csv"

def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def check_outcome(outcome, source, threshold=THRESHOLD):
    """Return (status, edit_distance, matched_span) for one outcome."""
    o, s = norm(outcome), norm(source)  # both lowercased before searching
    if not o or not s:
        return "missing", None, ""
    if o in s:
        return "exact", 0, o
    alignment = fuzz.partial_ratio_alignment(o, s)
    span = s[alignment.dest_start:alignment.dest_end]
    dist = Levenshtein.distance(o, span)
    status = "fuzzy" if alignment.score >= threshold else "missing"
    return status, dist, span


report = []  # one row per outcome

for _, row in extracted.iterrows():
    course_code, outcomes = row["id"], row["outcomes"]

    match = df.loc[df["identifier"] == course_code, "objectives"]
    if len(match) == 0:
        print(f"Failed to find {course_code}")
        continue
    if not isinstance(outcomes, list):
        continue

    objectives = match.iloc[0]
    if pd.isna(objectives):
        objectives = ""

    for outcome in outcomes:
        status, dist, span = check_outcome(outcome, objectives)
        report.append({
            "id": course_code,
            "status": status,
            "edit_distance": dist,
            "model_outcome": outcome,
            "closest_source_span": span,
        })

report_df = pd.DataFrame(report)
report_df.to_csv(OUTPUT_PATH, sep=";", index=False)

# summary: share of outcomes per status
total = len(report_df)
print(f"Outcomes checked: {total}")
for status in ("exact", "fuzzy", "missing"):
    n = (report_df["status"] == status).sum()
    print(f"  {status}: {n} ({n / total * 100:.1f}%)")