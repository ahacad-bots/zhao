"""Full NLP analysis of public comments on USCIS-2026-0298-0001.

Reads data/USCIS-2026-0298-comments.csv and produces, under analysis/output/:
  - comments_labeled.csv   per-comment stance label, scores, cues, sentiment,
                           duplicate-group id, dominant topic
  - stats.json             all aggregate numbers used by the report
  - topics.json            NMF topic model terms + sizes
  - ngrams.json            top distinctive terms per stance

Run from the repo root:  python3 analysis/run_analysis.py
"""

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stance import classify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_IN = os.path.join(ROOT, "data", "USCIS-2026-0298-comments.csv")
OUT = os.path.join(ROOT, "analysis", "output")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- load
rows = list(csv.DictReader(open(CSV_IN, encoding="utf-8")))
print(f"loaded {len(rows)} comments")

# ---------------------------------------------------------------- stance
analyzer = SentimentIntensityAnalyzer()
for r in rows:
    label, o, s, o_cues, s_cues = classify(r["comment_text"])
    r["stance"] = label
    r["oppose_score"] = o
    r["support_score"] = s
    r["oppose_cues"] = " | ".join(o_cues)
    r["support_cues"] = " | ".join(s_cues)
    # VADER on the first 4000 chars (long texts dilute the compound anyway);
    # descriptive only, never used to assign stance.
    r["vader_compound"] = round(
        analyzer.polarity_scores(r["comment_text"][:4000])["compound"], 4
    )

rule_counts = Counter(r["stance"] for r in rows)
print("rule-based stance (seed labels):", dict(rule_counts))

# ---------------------------------------------------------------- semi-supervised stance
# The cue rules are high-precision but low-recall: many commenters state a
# clear position without formulaic phrasing. Standard bootstrapping: train a
# linear classifier on the rule-labeled seeds, then accept only
# high-confidence predictions for the rest; low-confidence stays unclear.
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

seed_idx = [i for i, r in enumerate(rows) if r["stance"] in ("oppose", "support")]
unl_idx = [i for i, r in enumerate(rows)
           if r["stance"] == "neutral/unclear" and r["comment_text"].strip()]

clf = make_pipeline(
    TfidfVectorizer(stop_words="english", min_df=3, max_df=0.9,
                    ngram_range=(1, 2), sublinear_tf=True),
    LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
)
y_seed = [rows[i]["stance"] for i in seed_idx]
cv = cross_val_score(clf, [rows[i]["comment_text"] for i in seed_idx], y_seed, cv=5)
print(f"seed 5-fold CV accuracy: {cv.mean():.3f} +/- {cv.std():.3f}")

clf.fit([rows[i]["comment_text"] for i in seed_idx], y_seed)
proba = clf.predict_proba([rows[i]["comment_text"] for i in unl_idx])
classes = clf.classes_
# Threshold chosen by manual audit (2026-08-27): a stratified read of model
# predictions showed the 0.5-0.65 band unreliable, while a random sample of 40
# accepted predictions at p>=0.65 (seed 42) agreed with a human read 40/40
# (both support and oppose predictions). Below-threshold stays neutral/unclear.
CONF = 0.65
MANUAL_AUDIT = {"sample_size": 40, "agreed": 40, "seed": 42,
                "band_audited": ">=0.65", "date": "2026-08-27"}
model_assigned = 0
for row_i, p in zip(unl_idx, proba):
    j = int(np.argmax(p))
    rows[row_i]["model_prob"] = round(float(p[j]), 3)
    rows[row_i]["model_pred"] = classes[j]
    if p[j] >= CONF:
        rows[row_i]["stance"] = classes[j]
        rows[row_i]["stance_source"] = "model"
        model_assigned += 1
for r in rows:
    r.setdefault("model_prob", "")
    r.setdefault("model_pred", "")
    if "stance_source" not in r:
        r["stance_source"] = ("rule" if r["stance"] in ("oppose", "support")
                              else r["stance"])
print(f"model assigned {model_assigned} of {len(unl_idx)} unlabeled at p>={CONF}")

stance_counts = Counter(r["stance"] for r in rows)
print("final stance:", dict(stance_counts))
stance_source_counts = Counter(r["stance_source"] for r in rows)
seed_cv_accuracy = round(float(cv.mean()), 3)

# ---------------------------------------------------------------- duplicates
def normalize(t):
    return re.sub(r"[^a-z0-9 ]+", " ", re.sub(r"\s+", " ", t.lower())).strip()

norm_map = defaultdict(list)
for r in rows:
    norm_map[normalize(r["comment_text"])].append(r["comment_id"])

exact_groups = {k: v for k, v in norm_map.items() if len(v) > 1 and k}
exact_dup_comments = sum(len(v) for v in exact_groups.values())

# near-duplicates: cosine >= 0.85 on TF-IDF, connected components
texts = [r["comment_text"] for r in rows]
vec = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.95, sublinear_tf=True)
X = vec.fit_transform(texts)
sim = cosine_similarity(X, dense_output=False)

parent = list(range(len(rows)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

coo = sim.tocoo()
for i, j, v in zip(coo.row, coo.col, coo.data):
    if i < j and v >= 0.85:
        union(i, j)

comp = defaultdict(list)
for i in range(len(rows)):
    comp[find(i)].append(i)
near_groups = sorted((idxs for idxs in comp.values() if len(idxs) > 1),
                     key=len, reverse=True)
near_dup_comments = sum(len(g) for g in near_groups)
for gid, idxs in enumerate(near_groups, 1):
    for i in idxs:
        rows[i]["dup_group"] = f"G{gid:03d}"
for r in rows:
    r.setdefault("dup_group", "")

print(f"exact-duplicate groups: {len(exact_groups)} covering {exact_dup_comments} comments")
print(f"near-duplicate groups (cos>=0.85): {len(near_groups)} covering {near_dup_comments} comments")

# ---------------------------------------------------------------- topics (NMF)
# Model topics on all non-empty comments; report each topic's stance mix.
N_TOPICS = 8
tvec = TfidfVectorizer(stop_words="english", min_df=5, max_df=0.6,
                       ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
nonempty = [i for i, r in enumerate(rows) if r["comment_text"].strip()]
Xt = tvec.fit_transform([rows[i]["comment_text"] for i in nonempty])
nmf = NMF(n_components=N_TOPICS, random_state=42, init="nndsvda", max_iter=400)
W = nmf.fit_transform(Xt)
H = nmf.components_
terms = tvec.get_feature_names_out()

topics = []
dom = W.argmax(axis=1)
for k in range(N_TOPICS):
    idxs = [nonempty[i] for i in range(len(nonempty)) if dom[i] == k]
    top_terms = [terms[j] for j in H[k].argsort()[::-1][:12]]
    mix = Counter(rows[i]["stance"] for i in idxs)
    topics.append({
        "topic": k,
        "size": len(idxs),
        "top_terms": top_terms,
        "stance_mix": dict(mix),
        "examples": [rows[i]["comment_id"] for i in idxs[:3]],
    })
for i, k in zip(nonempty, dom):
    rows[i]["topic"] = int(k)
for r in rows:
    r.setdefault("topic", "")

# ---------------------------------------------------------------- n-grams per stance
STOP = set(ENGLISH_STOP_WORDS) | {"br", "39", "quot", "amp", "span", "style", "padding", "left", "nbsp", "px"}

def top_ngrams(docs, n, k=25):
    c = Counter()
    for d in docs:
        toks = [t for t in re.findall(r"[a-z][a-z']+", d.lower()) if t not in STOP]
        for i in range(len(toks) - n + 1):
            c[" ".join(toks[i:i + n])] += 1
    return c.most_common(k)

by_stance = defaultdict(list)
for r in rows:
    by_stance[r["stance"]].append(r["comment_text"])

ngrams = {
    st: {"unigrams": top_ngrams(docs, 1), "bigrams": top_ngrams(docs, 2),
         "trigrams": top_ngrams(docs, 3)}
    for st, docs in by_stance.items() if st != "unanalyzable"
}

# ---------------------------------------------------------------- misc stats
amounts = Counter()
for r in rows:
    for m in re.findall(r"\$[\d,]+(?:\.\d+)?", r["comment_text"]):
        amounts[m] += 1

lengths = [len(r["comment_text"].split()) for r in rows if r["comment_text"].strip()]
dates = Counter(r["posted_date"][:10] for r in rows)
vader_by_stance = {
    st: round(float(np.mean([float(r["vader_compound"]) for r in rs])), 4)
    for st, rs in [(s, [r for r in rows if r["stance"] == s])
                   for s in stance_counts] if rs
}

anon = sum(1 for r in rows if not (r["first_name"] or r["last_name"] or r["organization"]))
orgs = Counter(r["organization"] for r in rows if r["organization"])

stats = {
    "n_comments": len(rows),
    "stance_counts": dict(stance_counts),
    "stance_pct": {k: round(100 * v / len(rows), 1) for k, v in stance_counts.items()},
    "rule_seed_counts": dict(rule_counts),
    "stance_source_counts": dict(stance_source_counts),
    "seed_cv_accuracy": seed_cv_accuracy,
    "model_confidence_threshold": CONF,
    "manual_audit": MANUAL_AUDIT,
    "exact_dup_groups": len(exact_groups),
    "exact_dup_comments": exact_dup_comments,
    "near_dup_groups": len(near_groups),
    "near_dup_comments": near_dup_comments,
    "largest_near_dup_groups": [
        {"group": f"G{gi:03d}", "size": len(g),
         "stance": Counter(rows[i]['stance'] for i in g).most_common(1)[0][0],
         "sample_id": rows[g[0]]["comment_id"],
         "snippet": rows[g[0]]["comment_text"][:160]}
        for gi, g in enumerate(near_groups[:10], 1)],
    "unique_texts": len(norm_map),
    "word_len_mean": round(float(np.mean(lengths)), 1),
    "word_len_median": float(np.median(lengths)),
    "word_len_p90": float(np.percentile(lengths, 90)),
    "comments_by_date": dict(sorted(dates.items())),
    "vader_mean_by_stance": vader_by_stance,
    "dollar_amounts_top": amounts.most_common(12),
    "anonymous_count": anon,
    "named_orgs_top": orgs.most_common(15),
    "with_attachments": sum(1 for r in rows if r["attachments_count"] not in ("0", "", None)),
}

# ---------------------------------------------------------------- write outputs
fieldnames = list(rows[0].keys())
with open(os.path.join(OUT, "comments_labeled.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)

json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=2)
json.dump(topics, open(os.path.join(OUT, "topics.json"), "w"), indent=2)
json.dump(ngrams, open(os.path.join(OUT, "ngrams.json"), "w"), indent=2)
print("wrote comments_labeled.csv, stats.json, topics.json, ngrams.json")
