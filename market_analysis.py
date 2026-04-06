#!/usr/bin/env python3
"""
rg_keyword_extractor_final.py

Memory-safe keyword extractor:
 - upstream canonicalization (lowercase, lemmatize, remove determiners, normalize underscores)
 - spaCy lemmatized noun-phrases (cleaned)
 - CountVectorizer-based bigram detection + PMI/NPMI scoring
 - limit bigram vocabulary to top-K by score*count to avoid OOM
 - TF-IDF per company on augmented docs (NPs + selected bigrams)
 - optional post-scoring semantic clustering with Word2Vec

Outputs:
 - /rg_top_keywords_per_company.csv
 - /rg_global_bigram_pmi.csv
 - /rg_selected_bigram_pmi.csv
 - /rg_quality_report.json
 - /rg_term_clusters.csv (optional)
"""

import os
import re
import math
import json
from collections import Counter
from typing import List

import numpy as np
import pandas as pd
import spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.cluster import KMeans

try:
    from gensim.models import Word2Vec
except Exception:
    Word2Vec = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import torch
except Exception:
    torch = None

# -------------------- USER-TUNABLE PARAMETERS --------------------
INPUT_CSV = "./asset_events_df.csv"
OUTPUT_TOP = "rg_top_keywords_per_company.csv"
OUTPUT_BIGRAM_PMI = "rg_global_bigram_pmi.csv"
OUTPUT_BIGRAM_PMI_SELECTED = "rg_selected_bigram_pmi.csv"
OUTPUT_REPORT = "rg_quality_report.json"
OUTPUT_TERM_CLUSTERS = "rg_term_clusters.csv"

COMPANY_CANDIDATES = ["company", "company_name", "vendor", "organization", "org", "tenant", "cust", "customer"]
TITLE_CANDIDATES = ["title", "headline", "subject", "name"]
SUMMARY_CANDIDATES = ["summary", "description", "details", "body", "text"]

# cleaning & thresholds
REMOVE_CODE_TOKEN_MIN_DIGITS = 3
MIN_TOKEN_LEN = 2
MIN_PHRASE_TOKENS = 2

# bigram selection + PMI
BIGRAM_MIN_COUNT = 10         # require at least this many occurrences to consider a bigram
TOP_K_BIGRAMS = 5000         # LIMIT: choose top-K bigrams to keep (memory control). Tune down if OOM.
PMI_SMOOTH = 1.0
PMI_BOOST_ALPHA = 1.0
PMI_SCORE_MODE = "npmi"   # options: pmi, npmi

# canonicalization
CANONICALIZE_TEXT = True
DEDUP_CANONICAL_FOR_NP = True

# clustering (optional)
ENABLE_CLUSTERING = False
EMBEDDING_MODE = "sentence"  # options: word2vec, sentence
WORD2VEC_VECTOR_SIZE = 100
WORD2VEC_WINDOW = 5
WORD2VEC_MIN_COUNT = 2
SENTENCE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SENTENCE_DEVICE = "cuda"  # options: cuda, cpu, auto
CLUSTER_K = 30
CLUSTER_MIN_TERMS = 25

# TF-IDF
TFIDF_MIN_DF = 3
TFIDF_MAX_DF = 0.8
TFIDF_NGRAM_RANGE = (1, 2)
TOP_K_TERMS = 20

SPACY_MODEL = "en_core_web_sm"
# ---------------------------------------------------------------

TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9_][a-zA-Z0-9_\-\/]*[a-zA-Z0-9_]\b"

# Simple serial / timestamp patterns to remove
SERIAL_PATTERNS = [
    r"\b[A-Z]{1,3}\-?\d{2,}\b",   # ABC-1234, AB1234
    r"\b\d{4}-\d{2}-\d{2}\b",     # dates 2020-01-02
    r"\b\d{1,2}:\d{2}(:\d{2})?\b",# times 03:00, 03:00:00
    r"\bSN[:#]?\s*\w+\b",         # SN:12345
    r"\b0x[a-fA-F0-9]{3,}\b",     # hex
]
SERIAL_RE = re.compile("|".join(SERIAL_PATTERNS), flags=re.I)

def autodetect_column(df: pd.DataFrame, candidates: List[str]):
    cmap = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in cmap:
            return cmap[cand]
    return None

def basic_text_clean(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = re.sub(r"\s+", " ", s).strip()
    return s

def canonicalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def remove_serials(text: str) -> str:
    return SERIAL_RE.sub(" ", text or "")

def token_is_noise(tok: str) -> bool:
    if tok is None:
        return True
    tok = str(tok)
    if len(tok) < MIN_TOKEN_LEN:
        return True
    digits = sum(ch.isdigit() for ch in tok)
    if digits >= REMOVE_CODE_TOKEN_MIN_DIGITS:
        return True
    if re.match(r"^[A-Za-z]{0,2}\d+[A-Za-z0-9]*$", tok):
        return True
    return False

def canonicalize_term(term: str) -> str:
    if not isinstance(term, str):
        return ""
    term = term.replace("_", " ")
    term = re.sub(r"\s+", " ", term).strip().lower()
    term = term.replace(" ", "_")
    return term

def compute_pmi_npmi_from_counts(
    unigram_counts: Counter,
    bigram_counts: Counter,
    total_unigrams: int,
    smoothing=PMI_SMOOTH,
):
    pmi = {}
    npmi = {}
    denom_total = total_unigrams + smoothing
    for bg, bg_count in bigram_counts.items():
        parts = bg.split(" ")
        if len(parts) < 2:
            continue
        a, b = parts[0], parts[-1]
        ca = unigram_counts.get(a, 0) + smoothing
        cb = unigram_counts.get(b, 0) + smoothing
        cab = bg_count + smoothing
        pa = ca / denom_total
        pb = cb / denom_total
        pab = cab / denom_total
        if pa * pb > 0 and pab > 0:
            pmi_score = math.log2(pab / (pa * pb))
            npmi_score = pmi_score / (-math.log2(pab)) if pab < 1 else 0.0
        else:
            pmi_score = 0.0
            npmi_score = 0.0
        pmi[bg] = pmi_score
        npmi[bg] = npmi_score
    return pmi, npmi

def _resolve_score(pmi_scores: dict, npmi_scores: dict, mode: str) -> dict:
    if (mode or "").lower() == "pmi":
        return pmi_scores
    return npmi_scores

def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Input file not found: {INPUT_CSV}")

    print("Loading CSV...")
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    company_col = autodetect_column(df, COMPANY_CANDIDATES)
    title_col = autodetect_column(df, TITLE_CANDIDATES)
    summary_col = autodetect_column(df, SUMMARY_CANDIDATES)

    if company_col is None:
        raise ValueError("Could not detect company column. Columns: " + ", ".join(df.columns))
    if title_col is None and summary_col is None:
        raise ValueError("Could not find title/summary columns. Columns: " + ", ".join(df.columns))

    print(f"Detected columns: company='{company_col}', title='{title_col}', summary='{summary_col}'")

    # Combine text
    df["_title"] = df[title_col].fillna("").astype(str) if title_col else ""
    df["_summary"] = df[summary_col].fillna("").astype(str) if summary_col else ""
    df["_text_raw"] = (df["_title"] + " " + df["_summary"]).map(basic_text_clean)
    df["_text_clean"] = df["_text_raw"].map(remove_serials)
    if CANONICALIZE_TEXT:
        df["_text_norm"] = df["_text_clean"].map(canonicalize_text)
    else:
        df["_text_norm"] = df["_text_clean"]

    # Load spaCy
    print("Loading spaCy model...")
    nlp = spacy.load(SPACY_MODEL, disable=["ner"])

    # Extract noun-phrases and canonical tokens in one spaCy pass
    print("Extracting spaCy noun-phrases + tokens (may take time)...")
    np_lists = []
    tokenized_texts_list = []
    for doc in nlp.pipe(df["_text_norm"].tolist(), batch_size=64):
        phrases = []
        tokens = []
        for chunk in doc.noun_chunks:
            chunk_tokens = []
            for t in chunk:
                if t.is_stop or t.is_punct or t.is_space:
                    continue
                if t.pos_ == "DET":
                    continue
                if token_is_noise(t.text):
                    continue
                lemma = t.lemma_.lower()
                if len(lemma) >= MIN_TOKEN_LEN:
                    chunk_tokens.append(lemma)
            if len(chunk_tokens) >= MIN_PHRASE_TOKENS:
                phrases.append("_".join(chunk_tokens))

        for tok in doc:
            if tok.is_stop or tok.is_punct or tok.is_space:
                continue
            if tok.pos_ == "DET":
                continue
            if token_is_noise(tok.text):
                continue
            lemma = tok.lemma_.lower()
            if len(lemma) >= MIN_TOKEN_LEN:
                tokens.append(lemma)
            if tok.pos_ in ("NOUN", "PROPN"):
                if len(lemma) >= MIN_TOKEN_LEN:
                    phrases.append(lemma)

        if DEDUP_CANONICAL_FOR_NP:
            seen = set()
            out = []
            for p in phrases:
                cp = canonicalize_term(p)
                if cp and cp not in seen:
                    seen.add(cp)
                    out.append(cp)
            phrases = out
        else:
            phrases = [canonicalize_term(p) for p in phrases if p]
        tokens = [canonicalize_term(t) for t in tokens if t]
        np_lists.append(phrases)
        tokenized_texts_list.append(tokens)

    df["_np_list"] = np_lists
    texts_for_cv = [" ".join(toks) for toks in tokenized_texts_list]

    # Count unigrams and bigrams using CountVectorizer
    print("Computing unigram & bigram counts with CountVectorizer...")
    cv_all = CountVectorizer(ngram_range=(1,2), token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-\/]*[a-zA-Z0-9]\b", min_df=1)
    X_counts = cv_all.fit_transform(texts_for_cv)  # rows x terms (sparse)
    feature_names = np.array(cv_all.get_feature_names_out())
    doc_term_counts = np.asarray(X_counts.sum(axis=0)).ravel()  # total counts per term

    unigram_counts = Counter()
    bigram_counts = Counter()
    total_unigrams = 0
    for term, cnt in zip(feature_names, doc_term_counts):
        if " " in term:
            bigram_counts[term] = int(cnt)
        else:
            unigram_counts[term] = int(cnt)
            total_unigrams += int(cnt)

    print(f"Detected {len(unigram_counts)} unigrams, {len(bigram_counts)} bigrams; total tokens ≈ {total_unigrams}")

    # Compute PMI for bigrams
    print("Computing PMI/NPMI for bigrams...")
    pmi_scores, npmi_scores = compute_pmi_npmi_from_counts(
        unigram_counts, bigram_counts, total_unigrams, smoothing=PMI_SMOOTH
    )
    active_scores = _resolve_score(pmi_scores, npmi_scores, PMI_SCORE_MODE)

    # Filter bigrams by minimum count and positive PMI, then select top-K by (pmi * count)
    print("Filtering & selecting top-K bigrams (memory-safe)...")
    candidates = [(bg, bigram_counts.get(bg, 0), active_scores.get(bg, 0.0)) for bg in bigram_counts.keys()]
    # enforce min count and positive PMI
    candidates = [c for c in candidates if c[1] >= BIGRAM_MIN_COUNT and c[2] > 0.0]
    # score by pmi * count to favor both significance and frequency
    candidates.sort(key=lambda x: (x[2] * x[1], x[2], x[1]), reverse=True)
    selected_bigrams = [bg for bg, cnt, pmi in candidates[:TOP_K_BIGRAMS]]
    print(f"Selected {len(selected_bigrams)} bigrams (TOP_K_BIGRAMS={TOP_K_BIGRAMS})")

    # Export global bigram PMI table (sorted by PMI)
    bigram_rows = [{
        "bigram": b,
        "count": bigram_counts[b],
        "pmi": pmi_scores.get(b, 0.0),
        "npmi": npmi_scores.get(b, 0.0),
    } for b in sorted(bigram_counts.keys(), key=lambda x: active_scores.get(x, 0.0), reverse=True)]
    pd.DataFrame(bigram_rows).to_csv(OUTPUT_BIGRAM_PMI, index=False)
    print(f"Wrote global bigram PMI/NPMI table to: {OUTPUT_BIGRAM_PMI}")

    # Build row-level bigram tokens using the limited selected_bigrams vocabulary (memory-safe)
    print("Building row-level bigram tokens from selected bigrams (sparse operations)...")
    if selected_bigrams:
        bigram_vectorizer = CountVectorizer(vocabulary=selected_bigrams, token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-\/]*[a-zA-Z0-9]\b", ngram_range=(2,2))
        X_bi = bigram_vectorizer.transform(texts_for_cv)  # sparse matrix (n_rows x K)
        vocab_list = np.array(bigram_vectorizer.get_feature_names_out())
        X_bi_csr = X_bi.tocsr()
        row_bigram_tokens = []
        for row_idx in range(X_bi_csr.shape[0]):
            start = X_bi_csr.indptr[row_idx]
            end = X_bi_csr.indptr[row_idx+1]
            if start == end:
                row_bigram_tokens.append([])
                continue
            col_indices = X_bi_csr.indices[start:end]
            present = [vocab_list[c].replace(" ", "_") for c in col_indices]
            row_bigram_tokens.append([canonicalize_term(p) for p in present])
    else:
        row_bigram_tokens = [[] for _ in range(len(df))]

    df["_row_bigram_tokens"] = row_bigram_tokens

    # Build augmented doc per row: spaCy NP list (underscored) + selected bigrams
    def build_aug_doc(np_list: List[str], bigram_list: List[str]) -> str:
        parts = []
        if np_list:
            parts.append(" ".join([canonicalize_term(p) for p in np_list if p]))
        if bigram_list:
            parts.append(" ".join([canonicalize_term(p) for p in bigram_list if p]))
        return " ".join(parts).strip()

    df["_aug_doc"] = [build_aug_doc(n, b) for n, b in zip(df["_np_list"], df["_row_bigram_tokens"])]

    # Group into company-level documents
    print("Grouping into company-level documents...")
    df[company_col] = df[company_col].fillna("UNKNOWN").astype(str)
    grouped = df.groupby(company_col)["_aug_doc"].agg(lambda seq: " ".join([s for s in seq if s.strip()]))
    company_names = list(grouped.index)
    company_docs = list(grouped.values)
    print(f"Companies found: {len(company_docs)}")

    # TF-IDF on company docs
    print("Computing TF-IDF on company documents...")
    tfv = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=TFIDF_NGRAM_RANGE, min_df=TFIDF_MIN_DF, max_df=TFIDF_MAX_DF, stop_words="english")
    X_tfidf = tfv.fit_transform(company_docs)
    feature_names_tfidf = np.array(tfv.get_feature_names_out())
    print(f"TF-IDF matrix shape: {X_tfidf.shape}")

    # Compute boosted scores using normalized PMI for underscore bigrams
    max_score = max(active_scores.values()) if active_scores else 0.0
    def get_score_norm_for_term(term: str) -> float:
        # term may be "a_b" (underscore) or "a b" (space) depending on vectorizer; check both
        if "_" in term:
            as_space = term.replace("_", " ")
            val = active_scores.get(as_space, 0.0)
            return max(val, 0.0) / (max_score if max_score > 0 else 1.0)
        if " " in term:
            val = active_scores.get(term, 0.0)
            return max(val, 0.0) / (max_score if max_score > 0 else 1.0)
        return 0.0

    # Extract top terms per company and boost by PMI
    print("Extracting top terms per company with PMI boosting...")
    rows_out = []
    for i, comp in enumerate(company_names):
        vec = X_tfidf.getrow(i).toarray().ravel()
        if vec.sum() == 0:
            continue
        cand_idx = np.argsort(vec)[::-1][:TOP_K_TERMS * 4]
        cands = []
        for idx in cand_idx:
            term = feature_names_tfidf[idx]
            tfidf_score = float(vec[idx])
            score_norm = get_score_norm_for_term(term)
            boosted = tfidf_score * (1.0 + PMI_BOOST_ALPHA * score_norm)
            cands.append((term, tfidf_score, score_norm, boosted))
        cands.sort(key=lambda x: x[3], reverse=True)
        for rank, (term, tfidf_score, score_norm, boosted) in enumerate(cands[:TOP_K_TERMS], start=1):
            rows_out.append({
                "company": comp,
                "rank": rank,
                "term": term,
                "tfidf": tfidf_score,
                "score_norm": score_norm,
                "boosted_score": boosted
            })

    out_df = pd.DataFrame(rows_out)
    out_df.to_csv(OUTPUT_TOP, index=False)
    print(f"Wrote top keywords per company to: {OUTPUT_TOP}")

    # Write bigram PMI file (top selected bigrams first)
    bigram_pmi_rows = []
    for bg in selected_bigrams:
        bigram_pmi_rows.append({
            "bigram": bg,
            "count": bigram_counts.get(bg, 0),
            "pmi": pmi_scores.get(bg, 0.0),
            "npmi": npmi_scores.get(bg, 0.0),
        })
    pd.DataFrame(bigram_pmi_rows).to_csv(OUTPUT_BIGRAM_PMI_SELECTED, index=False)
    print(f"Wrote selected bigram PMI/NPMI to: {OUTPUT_BIGRAM_PMI_SELECTED}")

    # Diagnostics
    print("Computing diagnostics & quality report...")
    top_terms_list = out_df["term"].tolist()
    multi_word_ratio = np.mean([1 if ("_" in t or " " in t) else 0 for t in top_terms_list]) if len(top_terms_list) else 0.0
    ubiquitous = out_df.groupby("term")["company"].nunique().sort_values(ascending=False).head(20).to_dict()
    short_terms_freq = out_df[out_df["term"].str.len() <= 4]["term"].value_counts().to_dict()
    report = {
        "n_companies": len(company_docs),
        "n_top_terms_total": int(len(out_df)),
        "multi_word_ratio": float(multi_word_ratio),
        "ubiquitous_terms_top": ubiquitous,
        "short_terms_freq_top": short_terms_freq,
        "total_tokens_approx": int(sum(unigram_counts.values())),
        "detected_bigrams_total": int(len(bigram_counts)),
        "selected_bigrams": int(len(selected_bigrams)),
        "score_mode": PMI_SCORE_MODE
    }
    with open(OUTPUT_REPORT, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"Wrote quality report to: {OUTPUT_REPORT}")

    if ENABLE_CLUSTERING:
        term_stats = (
            out_df.groupby("term")
            .agg(avg_boosted=("boosted_score", "mean"), company_count=("company", "nunique"))
            .reset_index()
        )

        vectors = []
        terms_kept = []

        if EMBEDDING_MODE == "sentence":
            if SentenceTransformer is None:
                print("SentenceTransformer not available; install sentence-transformers to enable clustering.")
                vectors = []
            else:
                device = SENTENCE_DEVICE
                if device == "auto":
                    device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
                model = SentenceTransformer(SENTENCE_MODEL_NAME, device=device)
                texts = [t.replace("_", " ") for t in term_stats["term"].tolist()]
                emb = model.encode(texts, show_progress_bar=False, batch_size=128)
                vectors = [v for v in emb]
                terms_kept = term_stats["term"].tolist()
        else:
            if Word2Vec is None:
                print("Word2Vec not available; install gensim to enable clustering.")
                vectors = []
            else:
                print("Training Word2Vec for semantic clustering...")
                w2v = Word2Vec(
                    sentences=tokenized_texts_list,
                    vector_size=WORD2VEC_VECTOR_SIZE,
                    window=WORD2VEC_WINDOW,
                    min_count=WORD2VEC_MIN_COUNT,
                    workers=4,
                    sg=1,
                )

                for term in term_stats["term"].tolist():
                    parts = term.replace("_", " ").split()
                    word_vecs = [w2v.wv[p] for p in parts if p in w2v.wv]
                    if not word_vecs:
                        continue
                    vectors.append(np.mean(word_vecs, axis=0))
                    terms_kept.append(term)

        if len(terms_kept) < CLUSTER_MIN_TERMS:
            print("Not enough terms with vectors for clustering; skipping.")
        else:
            n_terms = len(terms_kept)
            k = min(CLUSTER_K, max(2, int(np.sqrt(n_terms))))
            print(f"Clustering {n_terms} terms into {k} clusters...")
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(np.vstack(vectors))

            cluster_df = pd.DataFrame({
                "term": terms_kept,
                "cluster_id": labels,
            })
            cluster_df = cluster_df.merge(term_stats, on="term", how="left")
            cluster_df.to_csv(OUTPUT_TERM_CLUSTERS, index=False)
            print(f"Wrote term clusters to: {OUTPUT_TERM_CLUSTERS}")
    print("Done.")

if __name__ == "__main__":
    main()
