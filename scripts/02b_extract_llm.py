import json
import os
import re
from tqdm import tqdm

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import PROCESSED_DIR, INTERIM_DIR, MODEL_ID

CSV_PATH = INTERIM_DIR / "SU_filtered.csv"
OUTPUT_PATH = PROCESSED_DIR / "llm" / "extracted.jsonl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
model.to(device)

SYSTEM_PROMPT = """You split the learning outcomes section of a university \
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

def extract_outcomes(text):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    try:
        output = model.generate(**inputs, max_new_tokens=4000, do_sample=False)
    except torch.cuda.OutOfMemoryError:
        print("Out of GPU memory during generation")
        torch.cuda.empty_cache()
        raise

    reply = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    return json.loads(match.group(0))["outcomes"]

df = pd.read_csv(CSV_PATH, sep=";")
# df = df.head(20)

done = set()
if os.path.exists(OUTPUT_PATH):
    with open(OUTPUT_PATH, encoding="utf-8") as f:
        done = {json.loads(line)["id"] for line in f}

with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
    for _, row in tqdm(df.iterrows(), total = len(df)):
        course_id = str(row["identifier"])
        if course_id in done:
            continue
        try:
            outcomes = extract_outcomes(str(row["objectives"]))
        except Exception as e:
            print(f"Error occurred while processing course {course_id}: {e}")
            outcomes = None
        f.write(json.dumps({"id": course_id, "outcomes": outcomes}, ensure_ascii=False) + "\n")
        f.flush()