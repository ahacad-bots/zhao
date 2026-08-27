"""Figures for the USCIS-2026-0298 comment analysis.

Produces PNGs under analysis/output/figures/. Colors follow a validated
data-viz palette: stance is a polarity, so it uses the diverging pair
(support = blue #2a78d6, oppose = red #e34948) with gray for neutral;
text wears ink colors, never series colors.
"""

import csv
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
C_SUPPORT = "#2a78d6"
C_OPPOSE = "#e34948"
C_NEUTRAL = "#b3b2ab"
GRID = "#e7e6e2"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "font.family": "DejaVu Sans",
})

rows = list(csv.DictReader(open(os.path.join(OUT, "comments_labeled.csv"), encoding="utf-8")))
stats = json.load(open(os.path.join(OUT, "stats.json")))
topics = json.load(open(os.path.join(OUT, "topics.json")))
N = len(rows)

STANCE_COLOR = {"support": C_SUPPORT, "oppose": C_OPPOSE, "neutral/unclear": C_NEUTRAL}
STANCE_NAME = {"support": "Support the rule", "oppose": "Oppose the rule",
               "neutral/unclear": "Neutral / unclear"}

def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

# ------------------------------------------------------- 1. stance distribution
order = ["support", "oppose", "neutral/unclear"]
counts = [stats["stance_counts"].get(s, 0) for s in order]
fig, ax = plt.subplots(figsize=(8.6, 3.4))
y = np.arange(len(order))[::-1]
bars = ax.barh(y, counts, height=0.58, color=[STANCE_COLOR[s] for s in order])
for yi, c, s in zip(y, counts, order):
    ax.text(c + 18, yi, f"{c:,}  ({100*c/N:.1f}%)", va="center", color=INK,
            fontweight="bold", fontsize=11)
ax.set_yticks(y, [STANCE_NAME[s] for s in order])
ax.set_xlim(0, max(counts) * 1.22)
ax.xaxis.set_visible(False)
despine(ax); ax.spines["bottom"].set_visible(False)
ax.set_title(f"Stance toward the proposed \\$103,265 H-1B fee (n = {N:,})",
             loc="left", pad=14, fontsize=12.5)
ax.text(0, -0.62, "2 attachment-only comments excluded from labeling",
        transform=ax.get_yaxis_transform(), color=INK2, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "stance_distribution.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------------- 2. topics x stance
TOPIC_LABELS = {
    0: "Protecting American workers / labor",
    1: "Jobs for citizens, visa program critique",
    2: "“Stronger audits & enforcement” form letter",
    3: "International talent & competitiveness",
    4: "Rulemaking mechanics, costs, legality",
    5: "“Hire Americans first”",
    6: "Fee level: raise it / set it higher",
    7: "End the H-1B program entirely",
}
tsorted = sorted(topics, key=lambda t: t["size"], reverse=True)
fig, ax = plt.subplots(figsize=(9.4, 5.2))
y = np.arange(len(tsorted))[::-1]
left = np.zeros(len(tsorted))
for st in ["support", "oppose", "neutral/unclear"]:
    vals = np.array([t["stance_mix"].get(st, 0) for t in tsorted], dtype=float)
    ax.barh(y, vals, left=left, height=0.6, color=STANCE_COLOR[st],
            label=STANCE_NAME[st], edgecolor=SURFACE, linewidth=2)
    left += vals
for yi, t in zip(y, tsorted):
    ax.text(left[list(y).index(yi)] if False else t["size"] + 8, yi,
            f"{t['size']}", va="center", color=INK2, fontsize=10)
ax.set_yticks(y, [TOPIC_LABELS[t["topic"]] for t in tsorted], fontsize=10.5)
ax.set_xlim(0, max(t["size"] for t in tsorted) * 1.14)
ax.set_xlabel("comments (dominant topic, NMF on TF-IDF)")
despine(ax)
ax.set_title("Comment themes and their stance mix", loc="left", pad=12)
ax.legend(loc="lower right", frameon=False, fontsize=10)
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "topics_stance.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------------- 3. comment length by stance
fig, ax = plt.subplots(figsize=(8.6, 3.6))
data, labels, colors = [], [], []
for st in order[::-1]:
    lens = [len(r["comment_text"].split()) for r in rows
            if r["stance"] == st and r["comment_text"].strip()]
    data.append(lens); labels.append(STANCE_NAME[st]); colors.append(STANCE_COLOR[st])
bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.55, showfliers=False,
                medianprops=dict(color=INK, linewidth=1.6))
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c); patch.set_alpha(0.85); patch.set_edgecolor(SURFACE)
ax.set_yticks(range(1, len(labels) + 1), labels)
ax.set_xlabel("words per comment (outliers hidden)")
for i, lens in enumerate(data, 1):
    ax.text(np.median(lens), i + 0.34, f"median {int(np.median(lens))}",
            color=INK2, fontsize=9.5, ha="center")
despine(ax)
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
ax.set_title("Opponents write long letters; supporters are brief", loc="left", pad=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "length_by_stance.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------------- 4. word clouds
STOP = set(ENGLISH_STOP_WORDS) | set(WordCloud().stopwords) | {
    "h1b", "h 1b", "1b", "visa", "visas", "fee", "fees", "rule", "proposed",
    "dhs", "uscis", "will", "would", "should", "one", "many", "also", "may",
    "us", "u", "s", "program", "petition", "petitions",
    "h", "b", "hb", "bs", "h b", "opt",
}

def make_cloud(texts, shades, fname, extra_stop=()):
    text = " ".join(texts).lower()
    text = re.sub(r"[^a-z' ]+", " ", text)
    rng = np.random.default_rng(11)
    def color_func(*a, **k):
        return shades[rng.integers(0, len(shades))]
    wc = WordCloud(width=1500, height=800, background_color=SURFACE,
                   stopwords=STOP | set(extra_stop), max_words=110,
                   color_func=color_func, prefer_horizontal=0.95,
                   min_font_size=11, random_state=11, collocations=True)
    wc.generate(text)
    wc.to_file(os.path.join(FIG, fname))

by = defaultdict(list)
for r in rows:
    by[r["stance"]].append(r["comment_text"])

BLUES = ["#2a78d6", "#1c5cab", "#5598e7", "#104281", "#256abf"]
REDS = ["#e34948", "#b93736", "#8f2a29", "#d95926", "#6d201f"]
GRAYS = ["#52514e", "#75746f", "#3a3937", "#8f8e88", "#2a2927"]

make_cloud(by["support"], BLUES, "wordcloud_support.png")
make_cloud(by["oppose"], REDS, "wordcloud_oppose.png")
make_cloud([r["comment_text"] for r in rows], GRAYS, "wordcloud_all.png")

# ------------------------------------------------------- 5. distinctive bigrams
ng = json.load(open(os.path.join(OUT, "ngrams.json")))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, st, c in [(axes[0], "support", C_SUPPORT), (axes[1], "oppose", C_OPPOSE)]:
    pairs = ng[st]["bigrams"][:12][::-1]
    names = [p[0] for p in pairs]; vals = [p[1] for p in pairs]
    ax.barh(range(len(pairs)), vals, color=c, height=0.62)
    ax.set_yticks(range(len(pairs)), names, fontsize=10)
    ax.set_title(STANCE_NAME[st], loc="left", color=INK)
    despine(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("occurrences")
fig.suptitle("Most frequent bigrams by stance", x=0.02, ha="left",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(FIG, "bigrams_by_stance.png"), dpi=160)
plt.close(fig)

print("figures written:", sorted(os.listdir(FIG)))
