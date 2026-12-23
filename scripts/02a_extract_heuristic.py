import csv
import json
import re

from config import INTERIM_DIR, PROCESSED_DIR


CSV_PATH = INTERIM_DIR / "SU_filtered.csv"
OUTPUT_PATH = PROCESSED_DIR / "heuristic" / "extracted.jsonl"

LIST_MARKER = re.compile(
    r"•|\*|(?<!\w)\d+[.)](?=\s)|(?<!\w)[a-zA-Z][.)](?=\s)|(?:^|\s)[–—-](?=\s)"
)
OUTCOME_SENTENCE_START = re.compile(
    r"(?<=[.!?])\s*(?=(?:studenten|studenterna)\s+"
    r"(?:ska|skall|kan|bör|har|förväntas)\b)",
    re.IGNORECASE,
)
REPEATED_OUTCOME_START = re.compile(
    r"\s+(?=Studenten\s+(?:ska|skall|kan|bör|har|förväntas)\b)"
)


def split_outcome_sentences(text):
    outcomes = []
    for sentence in OUTCOME_SENTENCE_START.split(text):
        outcomes.extend(
            part.strip()
            for part in REPEATED_OUTCOME_START.split(sentence)
            if part.strip()
        )
    return outcomes


def extract_outcomes(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []

    markers = list(LIST_MARKER.finditer(text))
    if markers:
        outcomes = []
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            outcome = text[marker.end():end].strip(" \t\r\n;")
            if outcome:
                outcomes.extend(split_outcome_sentences(outcome))
        return outcomes

    return split_outcome_sentences(text)


def parse_file(csv_path=CSV_PATH, output_path=OUTPUT_PATH):
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")
        with output_path.open("w", encoding="utf-8") as output_file:
            count = 0
            for row in reader:
                entry = {
                    "id": str(row["identifier"]),
                    "outcomes": extract_outcomes(row["objectives"]),
                }
                output_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                count += 1

    print(f"Wrote {count} course records to {output_path}")


if __name__ == "__main__":
    parse_file()