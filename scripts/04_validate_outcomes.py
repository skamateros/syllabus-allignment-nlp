import argparse
import json
import re
from collections import Counter

import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from config import DATA_DIR, INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR

parser = argparse.ArgumentParser()
parser.add_argument("--extraction", required=True, choices=['llm', 'heuristic'])
args = parser.parse_args()
extraction = args.extraction

THRESHOLD = 85  # fuzzy score (0-100) needed to count an outcome as "fuzzy" instead of "missing"

EXTRACTED_PATH = PROCESSED_DIR / extraction / "extracted.jsonl"
GOLD_STANDARD_PATH = DATA_DIR / "annotations" / "gold_standard_sample.json"
GOLD_REPORT_PATH = REPORTS_DIR / f"{extraction}_gold_standard_report.csv"
OUTPUT_PATH = REPORTS_DIR / f"{extraction}_validation_report.csv"

extracted = pd.read_json(EXTRACTED_PATH, lines=True, dtype={"id": str})
df = pd.read_csv(INTERIM_DIR / "SU_filtered.csv", delimiter=";", dtype={"identifier": str})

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


def match_outcomes(predicted, gold, threshold=THRESHOLD):
    similarities = [
        [fuzz.ratio(prediction, gold_outcome) for gold_outcome in gold]
        for prediction in predicted
    ]
    gold_to_prediction = {}

    def assign(prediction_index, seen_gold):
        candidates = sorted(
            range(len(gold)),
            key=lambda gold_index: similarities[prediction_index][gold_index],
            reverse=True,
        )
        for gold_index in candidates:
            if similarities[prediction_index][gold_index] < threshold:
                break
            if gold_index in seen_gold:
                continue
            seen_gold.add(gold_index)
            previous_prediction = gold_to_prediction.get(gold_index)
            if previous_prediction is None or assign(previous_prediction, seen_gold):
                gold_to_prediction[gold_index] = prediction_index
                return True
        return False

    for prediction_index in range(len(predicted)):
        assign(prediction_index, set())

    return [
        (prediction_index, gold_index)
        for gold_index, prediction_index in gold_to_prediction.items()
    ]


def evaluate_gold_standard(extracted, gold_path, output_path):
    with gold_path.open(encoding="utf-8") as gold_file:
        gold_data = json.load(gold_file)

    if not isinstance(gold_data, dict) or not isinstance(gold_data.get("Course-list"), list):
        raise ValueError(f"Expected a 'Course-list' array in {gold_path}")

    predictions_by_id = {
        str(row["id"]): row["outcomes"]
        for _, row in extracted.iterrows()
    }
    report = []

    for course in gold_data["Course-list"]:
        course_code = str(course["CourseCode"])
        gold_outcomes = course.get("ILO-list-sv")
        if not isinstance(gold_outcomes, list):
            continue

        gold = [norm(outcome) for outcome in gold_outcomes if isinstance(outcome, str) and norm(outcome)]
        if not gold:
            continue

        predicted_outcomes = predictions_by_id.get(course_code, [])
        if not isinstance(predicted_outcomes, list):
            predicted_outcomes = []
        predicted = [
            norm(outcome)
            for outcome in predicted_outcomes
            if isinstance(outcome, str) and norm(outcome)
        ]

        matches = match_outcomes(predicted, gold)
        matched = len(matches)
        exact_matched = sum(
            predicted[prediction_index] == gold[gold_index]
            for prediction_index, gold_index in matches
        )
        precision = matched / len(predicted) if predicted else 0.0
        recall = matched / len(gold)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        report.append({
            "id": course_code,
            "predicted_count": len(predicted),
            "gold_count": len(gold),
            "matched_count": matched,
            "exact_matched_count": exact_matched,
            "fuzzy_matched_count": matched - exact_matched,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "exact_match": Counter(predicted) == Counter(gold),
            "fuzzy_full_match": matched == len(predicted) == len(gold),
        })

    columns = [
        "id", "predicted_count", "gold_count", "matched_count",
        "exact_matched_count", "fuzzy_matched_count", "precision",
        "recall", "f1", "exact_match", "fuzzy_full_match",
    ]
    report_df = pd.DataFrame(report, columns=columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(output_path, sep=";", index=False)

    print(f"Gold-standard courses scored: {len(report_df)}")
    if report_df.empty:
        print("  No non-empty gold-standard annotations yet.")
        return

    matched_total = report_df["matched_count"].sum()
    predicted_total = report_df["predicted_count"].sum()
    gold_total = report_df["gold_count"].sum()
    precision = matched_total / predicted_total if predicted_total else 0.0
    recall = matched_total / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact_match_accuracy = report_df["exact_match"].mean()
    fuzzy_full_match_accuracy = report_df["fuzzy_full_match"].mean()

    print(f"  Exact-match course accuracy: {exact_match_accuracy * 100:.1f}%")
    print(f"  Fuzzy full-match course accuracy: {fuzzy_full_match_accuracy * 100:.1f}%")
    print(f"  Fuzzy outcome precision (threshold {THRESHOLD}): {precision * 100:.1f}%")
    print(f"  Fuzzy outcome recall (threshold {THRESHOLD}): {recall * 100:.1f}%")
    print(f"  Fuzzy outcome F1 (threshold {THRESHOLD}): {f1 * 100:.1f}%")
    print(f"  Per-course results: {output_path}")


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

evaluate_gold_standard(extracted, GOLD_STANDARD_PATH, GOLD_REPORT_PATH)
