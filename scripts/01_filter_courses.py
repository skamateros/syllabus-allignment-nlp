import pandas as pd
import re

from config import RAW_DIR, INTERIM_DIR

def main():

    corpus = pd.read_csv(RAW_DIR / "SU.csv", delimiter=';')
    corpus["start_date"] = pd.to_datetime(corpus["start_date"])
    corpus = corpus.sort_values("start_date", kind="stable").drop_duplicates(subset="identifier", keep="last")

    red_flags = ['praktik', 'projekt', 'project', 'thesis', 'uppsats', 'examensarbete', 'självständigt arbete']
    pattern = "|".join(re.escape(flag) for flag in red_flags)

    print("Before:", len(corpus))

    mask = corpus["name"].str.contains(pattern, case=False, na=False)
    removed = corpus.loc[mask, "identifier"]
    removed.to_csv(INTERIM_DIR / "SU_removed_ids.csv", index=False)
    corpus = corpus[~mask]

    print("After:", len(corpus))
    print("Removed:", mask.sum())
    # print(removed.to_string())

    corpus.to_csv(INTERIM_DIR / "SU_filtered.csv", sep=";", index=False, encoding="utf-8")

if __name__ == '__main__':
    main()