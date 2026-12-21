# Run as such:
# python3 correlation.py {pearsonr/spearmanr} {similarities_file} {corpus_annotated_file}
# python3 scripts/08_correlate_annotations.py spearmanr data/processed/llm/sbert_similarities.json data/annotations/annotations.json

from sys import argv
from scipy.stats import spearmanr, pearsonr
import pandas as pd
from sklearn.metrics import confusion_matrix, cohen_kappa_score
import json

import argparse

def agreement_report(llm, human, labels=(0, 1, 2)):
    # drop rows where the judge failed (None), then make sure labels are ints
    pairs = [(int(round(l)), int(h)) for l, h in zip(llm, human) if l is not None]
    llm_clean = [l for l, h in pairs]
    human_clean = [h for l, h in pairs]
    print(f"Pairs used: {len(pairs)} of {len(llm)}")

    cm = confusion_matrix(human_clean, llm_clean, labels=list(labels))
    cm_df = pd.DataFrame(
        cm,
        index=[f"human={l}" for l in labels],
        columns=[f"llm={l}" for l in labels],
    )
    print(cm_df)

    # same table as row percentages: of the items I labelled 0/1/2, what did the judge say?
    cm_pct = confusion_matrix(human_clean, llm_clean, labels=list(labels), normalize="true")
    print((pd.DataFrame(cm_pct, index=cm_df.index, columns=cm_df.columns) * 100).round(1))

    kappa = cohen_kappa_score(human_clean, llm_clean, weights="quadratic")
    print(f"Weighted kappa: {kappa:.3f}")

def correlation(f_similarities, f_corpus, method = spearmanr, show_confusion_matrix=False):
    print(f"Calculating {method.__name__} correlation...")
    x1 = []
    x2 = []

    if isinstance(f_similarities, str):
        with open(f_similarities, 'r') as f1:
            sims = json.load(f1)
    elif isinstance(f_similarities, dict):
        sims = f_similarities
    if isinstance(f_corpus, str):
        with open(f_corpus, 'r') as f2:
            corpus = json.load(f2)
    elif isinstance(f_corpus, dict):
        corpus = f_corpus
    
    similarities = {}

    for code, course in sims.items():
        if code not in similarities:
            similarities[code] = [[outcome['max_similarity']] for outcome in course['outcomes']]

    for course in corpus['Course-list']:
        course_code = course['CourseCode']
        if course_code in similarities:
            for outcome in similarities[course_code]:
                if isinstance(outcome, list):
                    x1.append(max(outcome))
                else:
                    x1.append(outcome)
            x2.extend(course["ILO-scores"])

    assert len(x1) == len(x2), "The two lists must have the same length"

    if show_confusion_matrix:
        agreement_report(x1, x2)

    result = method(x1, x2)

    print(f"Correlation coefficient: {result.correlation:.4f}; P-value: {result.pvalue:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Correlate similarity scores with manual annotations."
    )
    parser.add_argument("method", choices=["pearsonr", "spearmanr"],
                        help="correlation method")
    parser.add_argument("similarities_file",
                        help="JSON file with the similarity scores")
    parser.add_argument("corpus_file",
                        help="JSON file with the manual annotations")
    parser.add_argument("--confusion_matrix", action="store_true",
                        help="also print the confusion matrix")
    args = parser.parse_args()

    match args.method:
        case "pearsonr":
            method = pearsonr
        case "spearmanr":
            method = spearmanr

    correlation(
        method=method,
        f_similarities=args.similarities_file,
        f_corpus=args.corpus_file,
        show_confusion_matrix=args.confusion_matrix,
    )

if __name__ == '__main__':
    main()