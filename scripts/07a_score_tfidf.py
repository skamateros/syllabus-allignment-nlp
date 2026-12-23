import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import PROCESSED_DIR

import argparse

def tokens2string(tokens):
    return ' '.join(tokens)

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--extraction", required=True, choices=['llm', 'heuristic'])
    args = parser.parse_args()
    extraction = args.extraction

    with open(PROCESSED_DIR / extraction / "lemmatized.json", 'r') as f:
        corpus = json.load(f)

    # Fit on all content chunks and all ILOs
    all_texts = (
        [tokens2string(chunk) for course in corpus['Course-list'] for chunk in course['CourseContent']] +
        [tokens2string(outcome) for course in corpus['Course-list'] for outcome in course['ILO-list-sv']]
    )

    print('Fitting TF-IDF vectorizer...')
    vectorizer = TfidfVectorizer()
    vectorizer.fit(all_texts)

    print('Calculating similarities...')
    output = {}
    for course in corpus['Course-list']:
        course_code = course['CourseCode']

        content_chunks = [tokens2string(chunk) for chunk in course['CourseContent']]
        course_outcomes = [tokens2string(outcome) for outcome in course['ILO-list-sv']]

        if not content_chunks or not course_outcomes:
            output[course_code] = {
                'content_chunks': content_chunks,
                'outcomes': []
            }
            continue

        content_chunk_vecs = vectorizer.transform(content_chunks)
        outcome_vecs = vectorizer.transform(course_outcomes)

        output[course_code] = {
            'content_chunks': content_chunks,
            'outcomes': []
        }

        for outcome_idx, outcome in enumerate(course_outcomes):
            outcome_vec = outcome_vecs[outcome_idx]

            sim_list = [
                cosine_similarity(outcome_vec, content_chunk_vecs[i])[0][0]
                for i in range(content_chunk_vecs.shape[0])
            ]

            best_idx = sim_list.index(max(sim_list))
            best_sim = sim_list[best_idx]

            output[course_code]['outcomes'].append({
                'outcome': outcome,
                'max_similarity': best_sim,
                'chunk_index': best_idx,
                'matched_chunk': content_chunks[best_idx]
            })

    print('Saving similarities to JSON file...')
    with open(PROCESSED_DIR / extraction / f"tfidf_similarities.json", 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()