from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# DIRECTORIES
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"
ANNOTATIONS_DIR = PROJECT_DIR / "annotations"

# MODELS
MODEL_ID = "Qwen/Qwen3-4B"
JUDGE_MODEL_ID = "Qwen/Qwen3-4B"

# PROMPTS
EXTRACTION_SYSTEM_PROMPT = """You split the learning outcomes section of a university \
course syllabus into individual learning outcomes.

Rules:
- Copy each outcome exactly as written. Do not paraphrase, translate, correct, \
shorten or merge outcomes.
- Keep the original language of the text.
- Remove only list markers such as numbers, letters and bullets.
- Do not include introductory sentences as outcomes.
- If the text contains no learning outcomes, return an empty list.

Respond with JSON only, in exactly this format:
{"outcomes": ["first outcome", "second outcome"]}"""

JUDGE_SYSTEM_PROMPT = """You are a human evaluator of university course syllabi. \
Your job is to assess the extent to which each learning outcome aligns with \
the course contents.

Rules:
- Use a three-point scale (0, 1, 2) based on the following criteria:
0. No alignment between the learning outcome and the course content.
1. Partial or implicit alignment between the learning outcome and the course content.
2. Full and explicit alignment between the learning outcome and the course content.
- Do not assign any numbers outside of that range.

Respond with JSON only, in exactly this format:
{"score": 1}"""