import json
import os
import re
from tqdm import tqdm
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import *

parser = argparse.ArgumentParser()
parser.add_argument("--extraction", required=True, choices=['llm', 'heuristic'])
args = parser.parse_args()
extraction = args.extraction

INPUT_PATH = PROCESSED_DIR / extraction / "formatted.json"
OUTPUT_PATH = PROCESSED_DIR / extraction / "llm_similarities.json"
# For testing
# OUTPUT_PATH = PROCESSED_DIR / extraction / "sbert_similarities.json"


device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
print(f"using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, torch_dtype=torch.float16)
model.to(device)

SYSTEM_PROMPT = """You are a human evaluator of university course syllabi. \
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

def score_outcome(text):
    messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    generated = model.generate(**inputs, max_new_tokens=768, do_sample=False)
    reply = tokenizer.decode(
        generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    return json.loads(match.group(0))

with open(INPUT_PATH, 'r', encoding="utf-8") as f:
    corpus = json.load(f)


def save(output):
    tmp = OUTPUT_PATH.with_suffix(".tmp")
    with open(tmp, 'w', encoding="utf-8") as f:
        json.dump(output, f, indent = 2, ensure_ascii= False)
    os.replace(tmp, OUTPUT_PATH)

if os.path.exists(OUTPUT_PATH):
    with open(OUTPUT_PATH, 'r', encoding="utf-8") as f:
        output = json.load(f)
else:
    output = dict()

for i, course in enumerate(tqdm(corpus["Course-list"], total = len(corpus["Course-list"]))):
    course_id = course["CourseCode"]

    previous = output.get(course_id)
    if previous and all(o["max_similarity"] is not None for o in previous["outcomes"]):
        continue

    output[course_id] = {"outcomes": []}
    for outcome in course["ILO-list-sv"]:
        prompt = f"""Course contents: {course["CourseContent"]} \n Learning outcome: {outcome}"""
        try:
            response = score_outcome(prompt)
            score = float(response["score"])
            if not score in [0, 1, 2]:
                raise ValueError(f"Score {score} is out of bounds for outcome: {outcome}")
        
        except Exception as e:
            tqdm.write(f"{course_id} : {type(e).__name__} : {e}")
            response = {"score": None}

        output[course_id]["outcomes"].append({
                        "outcome": outcome,
                        "max_similarity": response["score"]
                    })

    if i % 25 == 0:
        save(output)

save(output)
