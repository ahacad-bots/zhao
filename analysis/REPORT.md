# Public Comment Analysis — Proposed $103,265 H-1B Cap-Subject Petition Fee

**Docket:** USCIS-2026-0298 · **Document commented on:** USCIS-2026-0298-0001
**Corpus:** 2,430 public comments (IDs 0005–2431), posted 2026-08-25 → 2026-08-26
**Analysis date:** 2026-08-27 · **Code:** `analysis/` in this repository

---

## 1. Executive summary

**A clear majority of the comments filed so far support the proposed fee — most
of them because they are hostile to the H-1B program itself — while a smaller,
far more formal bloc of opponents asks DHS to withdraw the rule.**

| Stance toward the proposed rule | Comments | Share |
|---|---:|---:|
| **Support** (incl. "fee should be even higher" / "end H-1B entirely") | **1,705** | **70.2%** |
| **Oppose** (withdraw / reconsider / reduce the fee) | **330** | **13.6%** |
| **Neutral / unclear** (no confident stance signal) | 393 | 16.2% |
| Unanalyzable (attachment-only, no text) | 2 | 0.1% |

![Stance distribution](output/figures/stance_distribution.png)

Key findings:

1. **Support is dominated by anti-H-1B sentiment, not fee-policy reasoning.**
   The largest support themes are "hire Americans first," "the program is
   abused / fraudulent," and "end H-1B entirely." A large sub-bloc says the
   fee is *too low* and proposes $250k, $500k, or $1M ("Fee level: raise it"
   topic, 235 comments).
2. **Opposition is concentrated, articulate, and legally framed.** Opposing
   comments are ~3.8× longer than supporting ones (median 272 vs 72 words),
   frequently use the formal register of regulatory comment ("I respectfully
   urge DHS to withdraw the proposed rule"), and raise competitiveness,
   international-student, small-business/startup, and Administrative Procedure
   Act arguments (30-day comment period, $8.8B annual cost estimate,
   cost-benefit data).
3. **The residual "neutral/unclear" bucket leans support.** Manual reading of
   below-threshold comments found many implicit supporters (generic anti-H-1B
   venting) and some borderline opposers; 70.2% support is therefore best read
   as a **floor**, not a ceiling.
4. **Organized campaigns are present but small.** 49 groups of verbatim
   duplicate comments (106 comments) and 53 near-duplicate clusters (127
   comments, TF-IDF cosine ≥ 0.85) — e.g., a 61-comment template family
   demanding "stronger audits, better enforcement, real documentation of U.S.
   applicants" (support side) and a 10-comment formal legal template (oppose
   side). ~95% of texts are unique: this is largely genuine individual input,
   not an astroturf flood.
5. **Every single comment is anonymous in the metadata** (no first/last name,
   no organization field populated in any of the 2,430 records); 28 comments
   carry file attachments (not analyzed here).

**Caveat:** public comment dockets are not opinion polls. They measure who
showed up in the first two days of a 30-day window, and both mobilized
constituencies (laid-off tech workers; international students/H-1B holders)
are heavily self-selected. The numbers describe this corpus, not U.S. public
opinion.

---

## 2. Data

- Source: Mirrulations open-data mirror of regulations.gov (byte-identical
  per-comment JSON from the official v4 API), snapshot containing comments
  posted through 2026-08-26; extracted to `data/USCIS-2026-0298-comments.csv`.
- 2,430 comments; comment texts have HTML tags/entities normalized to plain
  text. 2 comments are attachment-only ("See attached file(s)") with no
  analyzable text.
- Mean length 147 words, median 83, 90th percentile ~398 words.
- Most-cited dollar figures: `$103,265` (818 mentions), `$100,000` (230),
  `$8.8` billion (82, the rule's estimated annual cost), plus proposed
  *higher* fees: `$500,000` (28), `$250,000` (25), `$1,000,000` (20).

## 3. Method

The pipeline is fully reproducible: `python3 analysis/run_analysis.py` then
`python3 analysis/make_figures.py`.

**Stance ≠ sentiment.** A comment can be angry yet supportive ("End this scam
program — the fee is a great start") or polite yet opposed ("I respectfully
urge DHS to withdraw"). VADER confirms this: mean sentiment compound is
*higher* for opposing comments (+0.49) than supporting ones (+0.13), because
opponents write in courteous formal register. Sentiment scores are therefore
reported only as a descriptive check and never used to assign stance.

Stance is assigned in two audited stages:

1. **High-precision cue rules** (`analysis/stance.py`): ~40 regex patterns for
   explicit performative stance ("I strongly oppose…", "urge DHS to
   withdraw…", "I support the proposed rule", "the fee should be even
   higher"), each match recorded per comment for auditability. This labels 471
   seed comments (278 oppose, 193 support).
2. **Semi-supervised bootstrap**: a TF-IDF (1–2 gram) + logistic regression
   classifier trained on the seeds (5-fold cross-validation accuracy 0.951)
   scores the remaining comments. Predictions are accepted only at
   probability ≥ 0.65; everything below stays "neutral/unclear".
   The threshold was set by a **manual audit**: predictions in the 0.50–0.65
   band were unreliable on inspection, while a random sample of 40 accepted
   predictions (seed 42) agreed with a human read **40/40**, including the
   minority-class (oppose) predictions.

Other components:

- **Duplicate/campaign detection** — exact match on normalized text plus
  connected components of TF-IDF cosine ≥ 0.85.
- **Topic modeling** — NMF (8 components) on TF-IDF of 1–2 grams; each
  comment assigned its dominant topic; stance mix computed per topic.
- **Lexical analysis** — stance-conditional unigram/bigram/trigram
  frequencies and word clouds (stopwords + docket boilerplate removed).

## 4. Results

### 4.1 What each side says

![Topics and stance mix](output/figures/topics_stance.png)

| Theme (NMF topic) | n | Stance profile |
|---|---:|---|
| Jobs for citizens, visa program critique | 659 | 85% support |
| End the H-1B program entirely | 323 | 94% support |
| Protecting American workers / labor | 315 | 84% support |
| "Hire Americans first" | 312 | 95% support |
| International talent & competitiveness | 280 | 74% oppose |
| Rulemaking mechanics, costs, legality | 243 | oppose-leaning, most formal |
| Fee level: raise it / set it higher | 235 | 76% support |
| "Stronger audits & enforcement" template | 61 | 97% support |

Supporters' signature trigrams: *qualified american workers*, *step right
direction*, *stronger audits better enforcement*. Opponents': *urge dhs
withdraw*, *oppose proposed additional*, *respectfully urge dhs*, plus
*highly skilled*, *small businesses*, *international students*.

![Bigrams by stance](output/figures/bigrams_by_stance.png)

**Support word cloud** — the vocabulary of labor-market grievance
(*american worker, job, employer, foreigner, wage, fraud, abuse, hire*):

![Support word cloud](output/figures/wordcloud_support.png)

**Oppose word cloud** — the vocabulary of formal rulemaking and
competitiveness (*employer, cost, cap subject, withdraw, international
student, innovation, talent, small businesses*):

![Oppose word cloud](output/figures/wordcloud_oppose.png)

### 4.2 Register and effort

![Length by stance](output/figures/length_by_stance.png)

Opposing comments (median 272 words) are close to four times the length of
supporting ones (median 72). The opposition reads as coordinated formal
advocacy (students, workers, and employers citing the APA, the $8.8B cost
figure, and the 30-day comment window); support reads as short, high-volume
individual grievance.

### 4.3 Campaigns and duplicates

- 2,371 of 2,430 texts are unique after normalization (~97.6%).
- Largest clusters: a 10-comment formal legal template (oppose side,
  "DHS Docket No. USCIS-2026-0298 / RIN 1615-AD20…"), the 61-comment
  "stronger audits, better enforcement" family (support side, detected by the
  topic model; 5+ verbatim copies), and several 3–5 copy support templates.
- Conclusion unchanged with duplicates removed: dropping all duplicate copies
  shifts the support share by well under 2 points.

## 5. Reliability & limitations

- **Labeled precision:** seed rules are explicit-cue matches (precision
  verified by reading matched cues); model-accepted labels audited at 40/40
  on a random sample. Residual error at the observed audit rate would move
  the headline shares by at most a few percentage points and cannot reverse a
  5:1 support/oppose ratio.
- **Direction of residual bias:** the 393 unlabeled comments visibly lean
  support on manual inspection, so the support share is conservative.
- **"Support" is heterogeneous:** it includes both "finalize the rule as
  proposed" and "this doesn't go far enough / abolish H-1B." Both are counted
  as supporting because both favor the rule over the status quo; readers who
  want the narrow "finalize as proposed" bloc should subtract the
  "raise it higher" and "end the program" topics.
- **Coverage:** first ~2 days of a 30-day comment period, from a mirror
  snapshot; late-arriving organizational letters (law firms, universities,
  industry associations — typically opposed, typically with attachments)
  often land near the deadline and could shift the balance.
- **28 attachment PDFs were not read**; 2 comments were attachment-only.
- **Not a poll.** Self-selected commenters; anonymity throughout; per-comment
  weight says nothing about how many people each commenter represents.

## 6. Repository artifacts

| Path | Contents |
|---|---|
| `data/USCIS-2026-0298-comments.csv` | raw corpus (21 columns) |
| `analysis/stance.py` | auditable stance cue rules |
| `analysis/run_analysis.py` | full pipeline (stance, dupes, topics, n-grams) |
| `analysis/make_figures.py` | all figures |
| `analysis/output/comments_labeled.csv` | per-comment stance, cues, scores, topic, dup-group |
| `analysis/output/stats.json`, `topics.json`, `ngrams.json` | aggregate results |
| `analysis/output/figures/` | PNG figures used above |
