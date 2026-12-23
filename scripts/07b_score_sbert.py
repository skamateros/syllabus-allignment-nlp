import json
import re

from torch.nn.functional import cosine_similarity
import torch

from sentence_transformers import SentenceTransformer

from config import PROCESSED_DIR

import argparse

def sliding_window(sentences, window_size=2, stride=1):
    chunks = []
    for i in range(0, len(sentences), stride):
        chunk = ". ".join(sentences[i:i+window_size])
        if chunk:
            chunks.append(chunk)
    return chunks

def get_sentences(text):
    abbreviations = ['hp.', 't.ex.', 'd.v.s.', 'm.m.', 'bl.a.', 'etc.', 'e.g.', 'i.e.', 'ca.', 'ev.', 'fr.o.m.', 't.o.m.', 'inkl.', 'exkl.', 'o.s.v.']
    placeholder_map = {}
    for i, abbr in enumerate(abbreviations):
        placeholder = f"__ABBR_{i}__"
        placeholder_map[placeholder] = abbr

        text = re.sub(
            re.escape(abbr),
            placeholder,
            text,
            flags=re.IGNORECASE
        )

    sentences = re.split(r'(?<!\b[a-zA-Z]\.)(?<!\b\d\.)(?<=[.!?])\s+', text)

    restored = []
    for sentence in sentences:
        for placeholder, abbr in placeholder_map.items():
            sentence = sentence.replace(placeholder, abbr)
        restored.append(sentence.strip())
    
    final = []
    for sentence in restored:
        if re.search(r'•', sentence):
            sub_sentences = re.split(r'•', sentence)
            final.extend([sub.strip() for sub in sub_sentences if sub.strip()])
        else:
            final.append(sentence)
        
    return [s for s in final if s]

# Custom JSON Encoder to handle pytorch tensors
class TensorEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        return super().default(obj)
        
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--extraction", required = True, choices=['llm', 'heuristic'])
    args = parser.parse_args()
    extraction = args.extraction

    device = torch.device('mps' if torch.mps.is_available() else 'cpu')
    print(f'Using device: {device}')

    with open(PROCESSED_DIR / extraction / "formatted.json", 'r') as f:
        corpus = json.load(f)
          
    model = SentenceTransformer('KBLab/sentence-bert-swedish-cased', device=device)

    output = {}

    for course in corpus['Course-list']:
        content_chunks = get_sentences(course['CourseContent'])
        content_chunk_embeds = model.encode(content_chunks, convert_to_tensor=True)

        course_outcomes = course['ILO-list-sv']
        outcome_embeds = model.encode(course_outcomes, convert_to_tensor=True)
            
        output[course['CourseCode']] = {
                'content_chunks' : content_chunks,
                'outcomes': []
}
        for outcome_embed, outcome in zip(outcome_embeds, course_outcomes):
            sim_list = [cosine_similarity(outcome_embed, chunk_embed, dim = 0).item() for chunk_embed in content_chunk_embeds]

            best_idx = sim_list.index(max(sim_list))
            best_sim = sim_list[best_idx]

            output[course['CourseCode']]['outcomes'].append({
                'outcome': outcome,
                'max_similarity': best_sim,
                'chunk_index': best_idx,
                'matched_chunk': content_chunks[best_idx]
            })

    with open(PROCESSED_DIR / extraction / f"sbert_similarities.json", 'w') as f:
        json.dump(output, f, indent=2, cls=TensorEncoder, ensure_ascii=False)

if __name__ == '__main__':
    main()