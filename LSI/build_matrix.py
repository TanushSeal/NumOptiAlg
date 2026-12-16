"""Build the term-by-document matrix A = [a_ij] (Berry, Dumais & O'Brien 1994, Eq. 4).

a_ij = number of times term i occurs in document (book title) j.  A is m x n (terms x documents), sparse.

Parsing follows the paper's book-title demonstration (Section 3):
  * lowercase, split on punctuation (so "Semi-Martingales" -> semi, martingales); drop words with digits
  * drop stop words such as "and", "of", "the"
  * merge simple plurals ("problems" -> "problem", "integrals" -> "integral"), as Table 3 does
  * keep only terms that appear in more than one title (the paper's indexing rule)
No term weighting is applied here; that is the separate L(i,j) * G(i) step of Eq. 5.

Outputs (in data/):
  tdm.npz          sparse m x n matrix A (scipy CSC)
  terms.txt        row labels: term i on line i
  documents.csv    column labels: title of document j on row j
"""
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).parent
DATA = ROOT / "data"

# Function words only. Generic lists (e.g. scikit-learn's) also drop content words such as
# "system" and "part", which are meaningful index terms in academic titles.
STOP_WORDS = set("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each either few for from further
had has have having he her here hers him his how i if in into is it its itself just me more most my
neither no nor not of off on once only or other our ours out over own same she should so some such
than that the their theirs them then there these they this those through to too under until up upon
us very via was we were what when where whether which while who whom whose why will with within
without would you your yours
""".split())


def normalize(token):
    """Collapse simple English plurals so 'problems' and 'problem' index the same term."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def words(text):
    """Lowercase ASCII words of a title, without stop words or single letters."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    # Split on anything but letters/digits, then drop tokens with digits ("19th", "2020", "covid19").
    return [t for t in re.findall(r"[a-z0-9]+", text)
            if t.isalpha() and len(t) > 1 and t not in STOP_WORDS]


def tokenize(text):
    """Index terms of a text (also used later to turn a query into terms)."""
    return [normalize(t) for t in words(text)]


def term_document_matrix(docs, min_docs=2):
    """Return (A, terms, kept) where A is the sparse m x n count matrix.

    terms: row labels (most common surface form of each merged term, e.g. 'equations')
    kept:  indices into `docs` of the documents that contain at least one indexed term
    """
    raw_tokens = [words(d) for d in docs]
    tokens = [[normalize(t) for t in toks] for toks in raw_tokens]

    df = Counter(t for toks in tokens for t in set(toks))  # document frequency
    vocab = sorted(t for t, c in df.items() if c >= min_docs)
    row = {t: i for i, t in enumerate(vocab)}

    # Label each term with its most frequent surface form ("equations" rather than "equation").
    forms = Counter((normalize(t), t) for toks in raw_tokens for t in toks)
    best = {}
    for (key, form), c in forms.most_common():
        best.setdefault(key, form)
    terms = [best[t] for t in vocab]

    kept, rows, cols, vals = [], [], [], []
    for j_doc, toks in enumerate(tokens):
        counts = Counter(t for t in toks if t in row)
        if not counts:
            continue
        j = len(kept)
        kept.append(j_doc)
        for t, c in counts.items():
            rows.append(row[t]); cols.append(j); vals.append(c)
    A = sp.csc_matrix((np.array(vals, dtype=np.float64), (rows, cols)), shape=(len(vocab), len(kept)))
    return A, terms, kept


def main(titles_csv=DATA / "academic_book_titles.csv", out_dir=DATA):
    titles = pd.read_csv(titles_csv)["title"].astype(str).tolist()
    A, terms, kept = term_document_matrix(titles)

    out_dir = Path(out_dir)
    sp.save_npz(out_dir / "tdm.npz", A)
    (out_dir / "terms.txt").write_text("\n".join(terms) + "\n")
    pd.DataFrame({"title": [titles[j] for j in kept]}).to_csv(out_dir / "documents.csv", index=False)

    m, n = A.shape
    print(f"titles read:            {len(titles)}")
    print(f"titles with no indexed term (dropped): {len(titles) - n}")
    print(f"A = {m} terms x {n} documents, nnz = {A.nnz}, density = {A.nnz / (m * n):.5%}")
    print(f"indexed terms per title: mean {A.getnnz(axis=0).mean():.2f}")
    dfreq = np.asarray((A > 0).sum(axis=1)).ravel()
    top = np.argsort(-dfreq)[:15]
    print("most frequent terms:", ", ".join(f"{terms[i]} ({dfreq[i]})" for i in top))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
