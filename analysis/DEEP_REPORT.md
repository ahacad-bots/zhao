# Deep Analysis — Arguments, Speakers, Blame, and Register in the H-1B Fee Docket

Second-pass analysis of the 2,430 comments on USCIS-2026-0298-0001, going
beyond stance counts and topics. Produced by `analysis/deep_analysis.py`
(all lexicon matches recorded per comment for audit); aggregate numbers in
`analysis/output/deep_stats.json`.

---

## 1. The docket has two different contests: a head count and a word count

By head count the docket is 70/14 support/oppose. By **volume of argument**
it is much closer: the 330 opposing comments contain **31.1% of all words**
in the docket (113k of 364k), versus 53.9% for the 1,705 supporting comments.
The average opposer writes 342 words to the average supporter's 115.

| Register metric | Support | Oppose | Neutral |
|---|---:|---:|---:|
| Comments | 1,705 | 330 | 393 |
| Share of all words written | 53.9% | 31.1% | 15.0% |
| Mean words per comment | 115 | 342 | 139 |
| Median Flesch-Kincaid grade level | 11.4 | 13.5 | 13.4 |
| ALL-CAPS words (per 100 words) | 1.13 | 0.37 | 1.39 |
| Exclamation marks per 1,000 words | 6.4 | 0.04 | 6.5 |
| Comments citing legal authority (APA, 8 U.S.C., §, CFR, case law) | 1.1% | **24.5%** | 10.2% |

The exclamation-mark gap (6.4 vs 0.04 per 1,000 words — a factor of ~160) and
the legal-citation gap (24.5% vs 1.1%) capture the register split in two
numbers: support is written in vernacular outrage, opposition in the genre of
regulatory advocacy. One in four opposing comments cites legal authority;
these are the comments that matter if the rule is litigated.

## 2. Argument taxonomy — what each side actually argues

Share of each side's comments raising each argument (regex lexicons, matched
spans stored per comment):

**Opposition (n=330)** — arguments stack; the median opposer raises 3 of 7:

| Argument | % of opposers |
|---|---:|
| Startup & small-business burden | 62% |
| Talent flight / U.S. competitiveness | 59% |
| Macro-economic harm (innovation, GDP, offshoring) | 50% |
| Fee disproportionate to actual processing costs | 48% |
| International student / graduate hardship | 46% |
| Procedural & legal defects (APA, comment period, authority) | 25% |
| Healthcare / physician shortage | 11% |

Top co-occurring pairs: talent flight + small business (143 comments),
talent flight + economic harm (133), small business + economic harm (127) —
opposition comments read like multi-count briefs.

**Support (n=1,705)** — arguments are sparser; the modal supporter raises 1:

| Argument | % of supporters |
|---|---:|
| Fraud & program abuse | 34% |
| Hire / protect Americans first | 18% |
| Job displacement / trained-my-replacement | 15% |
| Wage suppression / cheap labor | 13% |
| Fee too low — go further | 10% |
| End H-1B entirely | 9% |
| Demand audits & enforcement | 6% |

**Fraud is the load-bearing support argument** — it co-occurs with nearly
every other support theme (displacement+fraud 122, fraud+Americans-first 110,
cheap-labor+fraud 103). The support side's case is less "this fee is good
policy" than "this program is corrupt, so punish it."

## 3. Who is speaking (explicit self-identifications; lower bounds)

69.3% of all comments use first-person voice. Explicit role statements
("I am a…", "as a…") split almost perfectly by stance:

| Self-identified role | n | Stance split |
|---|---:|---|
| U.S. citizen (stated) | 57 | 46 support / 5 oppose |
| Software engineer / developer / IT professional | 36 | 29 support / 2 oppose |
| International student / F-1 / OPT | 17 | **0 support / 16 oppose** |
| Laid-off / unemployed worker | 15 | **14 support / 0 oppose** |
| Veteran | 6 | 5 support / 0 oppose |
| Parent of affected worker/student | 4 | 4 support / 0 oppose |
| Immigrant / naturalized citizen | 3 | 3 support / 0 oppose |
| H-1B holder / visa worker | 3 | 2 support / 1 oppose |

Two mirror-image identities anchor the docket: laid-off American tech workers
(unanimously pro-fee) and international students (unanimously anti-fee).
Notably, the few self-identified naturalized citizens and even 2 of 3
self-identified H-1B holders side with the fee — several supporters
explicitly frame themselves as immigrants who "did it right."

## 4. Blame: who gets named

- **India dominates the docket's geography**: 188 comments mention India,
  119 "Indian", 88 "Indians" — and the "indian(s)" mentions are 94-97%
  support-side. Canada (58) and Australia (15) appear almost exclusively in
  opposition comments as talent-flight destinations; China (41) splits.
- **Named companies** (top): Microsoft (28), Amazon (24), Google (19),
  Infosys (12), Cognizant (12), IBM (9), Disney (9), Apple (8), Southern
  California Edison (7), TCS/Tata (10). Disney and SCE appear in the
  canonical "forced to train their replacements" stories; the Indian IT
  outsourcers appear as fraud/body-shop accusations; big tech as
  wage-suppression accusations.
- **Explicitly derogatory / nativist rhetoric** (conservative lexicon:
  "invaders", "third-world", IQ claims, "demographic engineering/replacement",
  etc.) appears in **69 comments — 2.8% of the corpus** (60 support-side, 9
  unclear, 0 oppose). It is a real, visible fringe of the support bloc, but a
  fringe: ~96% of supporting comments do not use this register.

## 5. What people concretely ask for (beyond yes/no)

| Policy ask | Comments | Mostly from |
|---|---:|---|
| Raise the fee above $103,265 | 335 | support (250) |
| Abolish H-1B / all work visas | 161 | support (148) |
| Stronger audits & enforcement | 106 | support (95) |
| Wage floor / minimum salary instead of (or with) a fee | 49 | mixed (23 sup / 15 opp) |
| Withdraw the rule entirely | 48 | oppose (45) |
| Close the university/nonprofit/hospital exemptions | 44 | mixed — opposers cite the exemption as proof of arbitrariness; supporters want no exemptions at all |
| Extend comment period / release DHS's cost data | 39 | oppose (24) |
| Lower the fee to a "proportionate" level | 17 | oppose (17) |
| Auction / wage-ranked allocation | 10 | support (8) |

Alternative fee amounts proposed (support side): $250,000 (25 comments),
$500,000 (24), $1,000,000 (18), $300,000 (12), $200,000 (10), up to
$10,000,000 (2). Only 17 comments in the whole docket ask for a *lower*
but non-zero fee — the "moderate middle" barely exists.

## 6. Discourse geometry

Projecting all comments into 2-D (TF-IDF → 50-dim SVD → t-SNE) shows the
structure directly (`analysis/output/figures/discourse_map.png`):

- **Opposition is one tight cluster** — a compact red island sharing
  vocabulary (fee mechanics, students, competitiveness, withdrawal), ringed
  by gray "unclear" comments that are stylistically opposition-adjacent
  (the below-threshold cases).
- **Support is a diffuse continent** — many sub-communities (fraud stories,
  layoff narratives, Americans-first slogans, raise-the-fee, end-the-program)
  that share stance but not vocabulary.
- Quantified: silhouette score between support and oppose in SVD space is
  0.121 — the sides are separable but not disjoint; the boundary region is
  where the classifier abstained.

## 7. Synthesis

The docket is two different documents interleaved. One is a **petition**: a
large, repetitive, angry sign-on campaign of individual grievance whose real
target is the H-1B program itself, for which the fee is merely the available
lever — a third of it alleging fraud, a fifth demanding an even bigger
number. The other is a **brief**: a tenth of the docket by count but a third
by volume, professionally registered, argument-dense (3 arguments per
comment), one quarter of it citing law, focused not on whether H-1B is good
but on whether *this fee* is lawful, proportionate, and wise.

For DHS, the comment-count "vote" and the substantive record point in
opposite directions: numerical sentiment favors the rule, while nearly all
of the legally cognizable objections it must answer in a final rule
(cost-basis, small-entity impact, comment-period adequacy, statutory
authority) come from the opposing tenth. That asymmetry — not the 70/14
split — is the docket's most consequential feature.

## Method notes & limitations

- All lexicons are conservative regex sets; every hit's matched span is
  reproducible from `deep_analysis.py`. Percentages are prevalence of
  *detected* arguments — lower bounds, since paraphrases evade regex.
- The derogatory-rhetoric lexicon was manually tightened after spot-checking
  (e.g., "overrun with abuse" no longer counts; "overrun with foreigners"
  does). Borderline cases remain judgment calls.
- Self-identification counts only *explicit* statements and undercounts
  (e.g., implied layoff stories without the exact phrasing).
- Readability uses a self-contained Flesch-Kincaid implementation
  (vowel-group syllable estimate) on comments ≥ 30 words.
- Figures: `discourse_map.png`, `argument_prevalence.png` in
  `analysis/output/figures/`.
