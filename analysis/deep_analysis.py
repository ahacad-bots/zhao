"""Second-pass, in-depth analysis of the USCIS-2026-0298 comment corpus.

Goes beyond stance counts and topics:
  A. Argument taxonomy — which specific arguments each side deploys (regex
     lexicons, matched spans recorded for auditability), plus co-occurrence.
  B. Speaker self-identification — "I am a / as a ..." role extraction.
  C. Blame & named entities — companies, countries, institutions by stance;
     prevalence of explicitly derogatory/nativist rhetoric on each side.
  D. Concrete policy asks — alternative fee levels, abolition, auctions,
     wage floors, exemption complaints.
  E. Register — ALL-CAPS/exclamation "shouting index", readability grade,
     legal-citation density, and effort-weighted (word-share) stance.
  F. Discourse geometry — SVD+t-SNE 2D map of all comments colored by stance.

Reads analysis/output/comments_labeled.csv; writes deep_stats.json and
figures. Run: python3 analysis/deep_analysis.py
"""

import csv
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np


def fk_grade(text):
    """Self-contained Flesch-Kincaid grade (vowel-group syllable estimate)."""
    sents = max(len(re.findall(r"[.!?]+", text)), 1)
    words = re.findall(r"[A-Za-z']+", text)
    if not words:
        return None
    syll = sum(max(len(re.findall(r"[aeiouy]+", w.lower())), 1) for w in words)
    return 0.39 * len(words) / sents + 11.8 * syll / len(words) - 15.59

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "output")
FIG = os.path.join(OUT, "figures")

rows = list(csv.DictReader(open(os.path.join(OUT, "comments_labeled.csv"), encoding="utf-8")))
for r in rows:
    r["text_lc"] = r["comment_text"].lower()
N = len(rows)
by_stance = defaultdict(list)
for r in rows:
    by_stance[r["stance"]].append(r)

def share(rs, total):
    return round(100 * len(rs) / total, 1) if total else 0.0

# =====================================================================
# A. ARGUMENT TAXONOMY
# Conservative regex lexicons. A comment "raises" an argument if any
# pattern matches; matched spans are kept for audit.
# =====================================================================
ARGUMENTS = {
    # ---- opposition arguments
    "O1 talent flight / competitiveness": r"(?:other countries|canada|australia|europe|abroad|global (?:race|talent|competition)|competitiv|brain drain|attract(?:ing)? (?:the )?(?:best|top|global|international) talent|talent (?:will|to) (?:leave|go))",
    "O2 student / graduate hardship": r"(?:student loans?|education loans?|tuition|opt\b|international (?:students?|graduates?)|master'?s degree|invested .{0,40}education|f-?1\b)",
    "O3 startup & small-business burden": r"(?:start-?ups?|small business|small employers?|small entities|nonprofits?|cannot afford .{0,30}fee|afford (?:the|this|such a) fee)",
    "O4 procedural / legal defects (APA)": r"(?:administrative procedure act|\bapa\b|comment period|arbitrary and capricious|statutory authority|ultra vires|unlawful|exceed(?:s|ing)? .{0,20}authority|regulatory flexibility|paperwork reduction|8 u\.?s\.?c|ina\s*§|§\s*214)",
    "O5 macro-economic harm": r"(?:innovation|economic growth|gdp|economy will|harm .{0,30}economy|tax (?:revenue|base)|offshor|outsourc.{0,40}(?:instead|more|increase)|jobs? (?:will )?(?:move|moving) (?:abroad|overseas))",
    "O6 healthcare / physician shortage": r"(?:physicians?|doctors?|nurses?|hospitals?|medical residents?|rural (?:areas|communities|hospitals)|health ?care (?:workforce|shortage|system))",
    "O7 fee disproportionate to real costs": r"(?:disproportionate|no (?:relationship|connection) to .{0,30}cost|actual cost of (?:processing|adjudicat)|cost recovery|8\.8 billion|far exceeds? .{0,30}cost)",
    # ---- support arguments
    "S1 wage suppression / cheap labor": r"(?:cheap(?:er)? (?:foreign )?labor|lower(?:ing)? wages|wage suppression|suppress(?:e[sd])? wages|undercut(?:ting)? (?:wages|salaries|american)|below[- ]market|reduced wages)",
    "S2 job displacement / replacement": r"(?:laid off|lay ?offs?|train(?:ing)? (?:my|his|her|their|our) (?:own )?replacements?|replaced? by (?:an? )?(?:h-?1b|foreign|visa)|lost (?:my|his|her|their) job|displac(?:e|ed|ing|ement)|forced to train)",
    "S3 fraud & program abuse": r"(?:fraud|abuse[ds]?|abusing|fake (?:resumes?|credentials?|degrees?)|scam|shell compan|loophole|body ?shops?|staffing (?:firms?|agenc)|gaming the)",
    "S4 hire / protect Americans first": r"(?:hire americans?|americans? first|american workers? first|jobs? (?:should go|belong) to americans?|qualified americans?|prioritiz\w+ americans?|put(?:ting)? americans)",
    "S5 fee too low — go further": r"(?:should be (?:even )?higher|(?:fee|it) is too low|not (?:high|nearly) enough|doesn'?t go far enough|go further|raise (?:it|the fee) (?:to|even)|\$[2-9]\d{2},?\d{3}|million dollar|1,?000,?000)",
    "S6 demand audits & enforcement": r"(?:stronger audits?|better enforcement|more (?:audits?|oversight|enforcement)|real documentation|accountability|stricter (?:enforcement|oversight|vetting)|crack ?down)",
    "S7 end H-1B entirely": r"(?:end (?:the )?(?:h-?1b|entire|whole|this) ?(?:program|visa)?\b|abolish|eliminate (?:the )?(?:h-?1b|program|visa)|scrap (?:the|it)|shut (?:it|the program) down|get rid of (?:the )?(?:h-?1b|program|it))",
}
arg_rx = {k: re.compile(v, re.I) for k, v in ARGUMENTS.items()}

arg_hits = {k: [] for k in ARGUMENTS}
for r in rows:
    r["arguments"] = []
    for k, rx in arg_rx.items():
        m = rx.search(r["comment_text"])
        if m:
            arg_hits[k].append(r)
            r["arguments"].append(k)

arg_stats = {}
for k, hits in arg_hits.items():
    side_of = k[0]  # 'O' or 'S'
    base = by_stance["oppose"] if side_of == "O" else by_stance["support"]
    in_base = [r for r in hits if r in base]
    arg_stats[k] = {
        "total_comments": len(hits),
        "pct_of_corpus": share(hits, N),
        "count_within_own_side": len(in_base),
        "pct_within_own_side": share(in_base, len(base)),
        "examples": [r["comment_id"] for r in in_base[:4]],
    }

# co-occurrence within each side (top pairs)
def co_occurrence(side, prefix):
    ids = [k for k in ARGUMENTS if k.startswith(prefix)]
    pairs = Counter()
    for r in by_stance[side]:
        got = [a for a in r["arguments"] if a.startswith(prefix)]
        for i in range(len(got)):
            for j in range(i + 1, len(got)):
                pairs[(got[i], got[j])] += 1
    return [{"pair": list(p), "count": c} for p, c in pairs.most_common(6)]

# arguments per comment (a depth/effort proxy)
opp_arg_counts = Counter(sum(1 for a in r["arguments"] if a.startswith("O")) for r in by_stance["oppose"])
sup_arg_counts = Counter(sum(1 for a in r["arguments"] if a.startswith("S")) for r in by_stance["support"])

# =====================================================================
# B. SELF-IDENTIFICATION — who is speaking
# =====================================================================
ROLE_PATTERNS = {
    "software engineer / developer / IT professional": r"(?:i(?:'m| am| have been| was)|as) an? .{0,25}?(?:software (?:engineer|developer)|developer|programmer|it professional|in (?:the )?(?:it|tech(?:nology)?) (?:industry|field|sector)|computer scientist)",
    "laid-off / unemployed worker": r"(?:i (?:was|got|am|have been) (?:laid off|unemployed|jobless|out of work)|lost my job|my (?:job|position) was (?:eliminated|outsourced|offshored))",
    "international student / F-1 / OPT": r"(?:i am an? international (?:student|graduate)|as an international (?:student|graduate)|i am (?:currently )?on (?:f-?1|opt|stem opt)|my opt)",
    "H-1B holder / visa worker": r"(?:i am (?:an? )?(?:h-?1b|visa) (?:holder|worker|employee)|i (?:came|moved) to the (?:us|united states) on an? h-?1b|i hold an? h-?1b|as an? h-?1b)",
    "immigrant / naturalized citizen": r"(?:i am an? (?:naturalized|legal) (?:citizen|immigrant)|i immigrated|as an? (?:naturalized citizen|legal immigrant)|my parents immigrated)",
    "U.S. citizen (stated)": r"(?:i am an? (?:us|u\.s\.|american) citizen|as an? (?:us|u\.s\.|american) citizen|as an american\b)",
    "veteran": r"(?:i(?:'m| am) a (?:\w+ ){0,3}veteran|as a (?:\w+ ){0,3}veteran|marine corps veteran|army veteran|navy veteran)",
    "manager / executive / recruiter": r"(?:i(?:'m| am| was) an? .{0,20}(?:hiring manager|recruiter|cto|ceo|director|executive|team lead|manager))",
    "teacher / professor / academic": r"(?:i(?:'m| am| was) a (?:teacher|professor|researcher|scientist)|as a (?:teacher|professor|researcher))",
    "parent (of affected worker/student)": r"(?:my (?:son|daughter|child|kids?)\b.{0,60}(?:job|tech|degree|graduat|unemploy|h-?1b))",
    "employer / business owner": r"(?:i (?:own|run) a (?:business|company|startup)|as a (?:business|startup) (?:owner|founder)|my (?:company|startup) (?:employs|sponsors|hires))",
    "retired": r"(?:i(?:'m| am) retired|as a retiree|i retired (?:in|after))",
}
role_rx = {k: re.compile(v, re.I) for k, v in ROLE_PATTERNS.items()}
role_stats = {}
for k, rx in role_rx.items():
    hits = [r for r in rows if rx.search(r["comment_text"])]
    mix = Counter(r["stance"] for r in hits)
    role_stats[k] = {"count": len(hits),
                     "support": mix.get("support", 0),
                     "oppose": mix.get("oppose", 0),
                     "neutral": mix.get("neutral/unclear", 0),
                     "examples": [r["comment_id"] for r in hits[:3]]}
any_first_person = [r for r in rows if re.search(
    r"\b(?:i|my|me|we|our)\b", r["text_lc"])]

# =====================================================================
# C. NAMED ENTITIES & BLAME
# =====================================================================
COMPANIES = ["infosys", "tcs", "tata", "wipro", "cognizant", "hcl",
             "tech mahindra", "accenture", "deloitte", "capgemini",
             "amazon", "google", "microsoft", "meta", "facebook", "apple",
             "nvidia", "intel", "ibm", "oracle", "cisco", "tesla",
             "walmart", "disney", "at&t", "verizon", "jpmorgan",
             "goldman", "unitedhealth", "optum", "micron", "qualcomm",
             "salesforce", "southern california edison", "boeing"]
COUNTRIES = ["india", "china", "canada", "australia", "mexico",
             "philippines", "pakistan", "germany", "uk", "ireland"]
def count_mentions(names):
    out = {}
    for name in names:
        rx = re.compile(r"\b" + re.escape(name) + r"\b", re.I)
        hits = [r for r in rows if rx.search(r["comment_text"])]
        if hits:
            mix = Counter(r["stance"] for r in hits)
            out[name] = {"comments": len(hits),
                         "support": mix.get("support", 0),
                         "oppose": mix.get("oppose", 0)}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["comments"]))

company_mentions = count_mentions(COMPANIES)
country_mentions = count_mentions(COUNTRIES)
india_adjacent = count_mentions(["indian", "indians"])

# explicitly derogatory / nativist rhetoric (conservative lexicon)
DEROG = re.compile(
    r"(?:invaders?|invasion|infest|low(?:er)?[- ]iq|iq of|third[- ]world|"
    r"go back to (?:their|your)|replace (?:us|whites?)|great replacement|"
    r"demographic (?:engineering|replacement|displacement)|"
    r"overrun (?:with|by) (?:foreigners?|indians?|immigrants?)|"
    r"parasit|vermin|flood(?:ing)? (?:of|our) (?:cheap )?(?:foreign|immigrant|indian))", re.I)
derog_hits = [r for r in rows if DEROG.search(r["comment_text"])]
derog_mix = Counter(r["stance"] for r in derog_hits)

# =====================================================================
# D. CONCRETE POLICY ASKS
# =====================================================================
ASKS = {
    "raise the fee above $103,265": r"(?:should be (?:even )?higher|raise (?:it|the fee)|too low|not (?:high|nearly) enough|\$(?:2[05]0|500),?000|\$?1,?000,?000|million)",
    "abolish H-1B / all work visas": arg_rx["S7 end H-1B entirely"].pattern,
    "auction / wage-ranked allocation": r"(?:auction|highest (?:wage|salary|bidder)|wage[- ](?:based|ranked|level) (?:allocation|selection|lottery)|salary[- ]based)",
    "wage floor / minimum salary": r"(?:minimum (?:salary|wage) (?:of|requirement)|pay (?:them )?(?:at least|above)|prevailing wage|wage floor|\$1[05]0k minimum)",
    "stronger audits & enforcement": arg_rx["S6 demand audits & enforcement"].pattern,
    "close exemptions (universities/nonprofits/hospitals)": r"(?:exempt(?:ions?|ed)?\b.{0,80}(?:universit|nonprofit|non-profit|hospital|research)|no (?:one|entity) should be exempt|remove (?:the )?exemptions?)",
    "withdraw the rule entirely": r"(?:withdraw (?:the|this) (?:proposed )?rule|rescind|abandon (?:the|this))",
    "shorten/extend nothing — lower the fee": r"(?:lower (?:the|this) fee|reduce (?:the|this) (?:proposed )?fee|fee should be (?:substantially |significantly )?(?:reduced|lowered)|more (?:reasonable|proportionate) fee)",
    "longer comment period / release data": r"(?:extend (?:the )?comment period|longer comment period|disclose|release (?:the|its|supporting) (?:data|analysis)|30[- ]day (?:comment )?(?:period|window) is)",
}
ask_stats = {}
for k, pat in ASKS.items():
    rx = re.compile(pat, re.I)
    hits = [r for r in rows if rx.search(r["comment_text"])]
    mix = Counter(r["stance"] for r in hits)
    ask_stats[k] = {"comments": len(hits), "support": mix.get("support", 0),
                    "oppose": mix.get("oppose", 0),
                    "neutral": mix.get("neutral/unclear", 0)}

# proposed alternative fee amounts (support side)
alt_fee = Counter()
for r in by_stance["support"]:
    for m in re.finditer(r"\$\s?([\d,]{3,11})(?:\s?(million|m|k))?", r["comment_text"]):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        unit = (m.group(2) or "").lower()
        if unit in ("million", "m"):
            v *= 1_000_000
        elif unit == "k":
            v *= 1_000
        if v > 103_265 and v <= 100_000_000:
            alt_fee[int(v)] += 1
alt_fee_top = alt_fee.most_common(10)

# =====================================================================
# E. REGISTER — shouting, readability, legal citations, effort weighting
# =====================================================================
LEGAL = re.compile(
    r"(?:8 u\.?s\.?c|ina\s*§|§|\bc\.?f\.?r\b|administrative procedure act|"
    r"\bapa\b|arbitrary and capricious|regulatory flexibility act|"
    r"paperwork reduction|executive order|proclamation|chevron|loper bright|"
    r"notice[- ]and[- ]comment|rin 1615)", re.I)

def register(rs):
    if not rs:
        return {}
    words_all, caps_ratio, excl_rate, grades, legal_n = [], [], [], [], 0
    for r in rs:
        t = r["comment_text"]
        words = re.findall(r"[A-Za-z']+", t)
        if not words:
            continue
        words_all.append(len(words))
        caps = [w for w in words if len(w) >= 3 and w.isupper() and w not in
                ("USA", "DHS", "OPT", "IT", "STEM", "USCIS", "APA", "INA",
                 "CFR", "RIN", "EAD", "GDP", "CEO", "PhD", "AI")]
        caps_ratio.append(len(caps) / len(words))
        excl_rate.append(1000 * t.count("!") / max(len(words), 1))
        if len(words) >= 30:
            g = fk_grade(t)
            if g is not None:
                grades.append(g)
        if LEGAL.search(t):
            legal_n += 1
    return {
        "n": len(rs),
        "total_words": int(sum(words_all)),
        "mean_words": round(float(np.mean(words_all)), 1),
        "caps_word_pct": round(100 * float(np.mean(caps_ratio)), 2),
        "exclamations_per_1000w": round(float(np.mean(excl_rate)), 2),
        "median_fk_grade": round(float(np.median(grades)), 1) if grades else None,
        "legal_citation_comments": legal_n,
        "legal_citation_pct": share([0] * legal_n, len(rs)),
    }

register_by_stance = {st: register(by_stance[st])
                      for st in ("support", "oppose", "neutral/unclear")}
total_words = sum(v["total_words"] for v in register_by_stance.values())
effort_share = {st: round(100 * v["total_words"] / total_words, 1)
                for st, v in register_by_stance.items()}

# =====================================================================
# F. DISCOURSE MAP — SVD + t-SNE
# =====================================================================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

texts = [r["comment_text"] for r in rows]
X = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.9,
                    sublinear_tf=True).fit_transform(texts)
Xs = TruncatedSVD(n_components=50, random_state=0).fit_transform(X)
xy = TSNE(n_components=2, random_state=0, perplexity=40,
          init="pca", max_iter=1000).fit_transform(Xs)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e7e6e2"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "text.color": INK,
                     "font.family": "DejaVu Sans"})
COLORS = {"support": "#2a78d6", "oppose": "#e34948",
          "neutral/unclear": "#b3b2ab", "unanalyzable": "#b3b2ab"}
fig, ax = plt.subplots(figsize=(9, 7))
for st, zorder in [("neutral/unclear", 1), ("support", 2), ("oppose", 3)]:
    idx = [i for i, r in enumerate(rows) if r["stance"] == st]
    ax.scatter(xy[idx, 0], xy[idx, 1], s=9, c=COLORS[st], alpha=0.55,
               linewidths=0, zorder=zorder,
               label=f"{st} ({len(idx)})")
ax.set_title("Semantic map of all 2,430 comments (TF-IDF → SVD → t-SNE)",
             loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_color(GRID)
leg = ax.legend(loc="upper right", frameon=False, fontsize=10, markerscale=2.2)
for t in leg.get_texts():
    t.set_color(INK2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "discourse_map.png"), dpi=160)
plt.close(fig)

# separation score: mean silhouette of support vs oppose in SVD space
from sklearn.metrics import silhouette_score
so_idx = [i for i, r in enumerate(rows) if r["stance"] in ("support", "oppose")]
sil = silhouette_score(Xs[so_idx], [rows[i]["stance"] for i in so_idx])

# ---- argument prevalence figure
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
for ax, prefix, color, title, base in [
    (axes[0], "S", "#2a78d6", "Support arguments (% of 1,705 supporters)", len(by_stance["support"])),
    (axes[1], "O", "#e34948", "Opposition arguments (% of 330)", len(by_stance["oppose"])),
]:
    items = sorted(((k, arg_stats[k]["pct_within_own_side"]) for k in ARGUMENTS
                    if k.startswith(prefix)), key=lambda kv: kv[1])
    names = [k[3:] for k, _ in items]
    vals = [v for _, v in items]
    ax.barh(range(len(items)), vals, color=color, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", color=INK2, fontsize=9.5)
    ax.set_yticks(range(len(items)), names, fontsize=10, color=INK)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK)
    ax.tick_params(colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "argument_prevalence.png"), dpi=160)
plt.close(fig)

# =====================================================================
# write results
# =====================================================================
deep = {
    "arguments": arg_stats,
    "argument_cooccurrence": {"oppose": co_occurrence("oppose", "O"),
                              "support": co_occurrence("support", "S")},
    "args_per_comment": {"oppose": dict(sorted(opp_arg_counts.items())),
                         "support": dict(sorted(sup_arg_counts.items()))},
    "roles": role_stats,
    "first_person_pct": share(any_first_person, N),
    "company_mentions": company_mentions,
    "country_mentions": country_mentions,
    "india_adjacent": india_adjacent,
    "derogatory_rhetoric": {"comments": len(derog_hits),
                            "pct_of_corpus": share(derog_hits, N),
                            "by_stance": dict(derog_mix),
                            "examples": [r["comment_id"] for r in derog_hits[:5]]},
    "policy_asks": ask_stats,
    "alternative_fee_proposals": alt_fee_top,
    "register_by_stance": register_by_stance,
    "effort_share_pct_of_all_words": effort_share,
    "support_oppose_silhouette": round(float(sil), 3),
}
json.dump(deep, open(os.path.join(OUT, "deep_stats.json"), "w"), indent=2)
print(json.dumps({k: deep[k] for k in
                  ("effort_share_pct_of_all_words", "support_oppose_silhouette",
                   "first_person_pct")}, indent=1))
print("wrote deep_stats.json + discourse_map.png + argument_prevalence.png")
