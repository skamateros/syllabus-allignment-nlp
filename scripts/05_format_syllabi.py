import csv
import json

from config import INTERIM_DIR, PROCESSED_DIR

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--extraction", required=True, choices=['llm', 'heuristic'])
args = parser.parse_args()
extraction = args.extraction

CSV_PATH = INTERIM_DIR / "SU_filtered.csv"
EXTRACTED_PATH = PROCESSED_DIR / extraction / "extracted.jsonl"
OUTPUT_PATH = PROCESSED_DIR / extraction / "formatted.json"

CSV_FIELDS = {
    "Department": "department_number",
    "CourseCode": "identifier",
    "CourseTitle": "name",
    "CourseContent": "plan_description",
}


def load_outcomes(path):
    outcomes_by_course = {}
    with path.open(encoding="utf-8") as extracted_file:
        for line in extracted_file:
            entry = json.loads(line)
            course_code = str(entry["id"])
            outcomes = entry["outcomes"]
            outcomes_by_course[course_code] = outcomes
    return outcomes_by_course


def format_syllabi(csv_path, extracted_path, output_path):
    outcomes_by_course = load_outcomes(extracted_path)
    syllabi = []
    matched_courses = set()

    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")
        required_columns = {*CSV_FIELDS.values()}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing columns in {csv_path}: {sorted(missing_columns)}")

        for row in reader:
            course_code = row["identifier"]
            if course_code not in outcomes_by_course:
                continue

            syllabus = {key: row[column] for key, column in CSV_FIELDS.items()}
            syllabus["ILO-list-sv"] = outcomes_by_course[course_code]
            syllabi.append(syllabus)
            matched_courses.add(course_code)

    unmatched_courses = outcomes_by_course.keys() - matched_courses
    if unmatched_courses:
        raise ValueError(
            f"Could not find course codes from {extracted_path} in {csv_path}: "
            f"{sorted(unmatched_courses)[:10]}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump({"Course-list": syllabi}, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")

    print(f"Wrote {len(syllabi)} course records to {output_path}")


if __name__ == "__main__":
    format_syllabi(CSV_PATH, EXTRACTED_PATH, OUTPUT_PATH)