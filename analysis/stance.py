"""Stance classification for public comments on USCIS-2026-0298-0001.

Classifies each comment's stance toward the proposed rule (the additional
$100,000/$103,265 H-1B fee) as OPPOSE / SUPPORT / NEUTRAL-UNCLEAR using
explicit, human-auditable stance cues rather than raw sentiment polarity —
a comment can be angry yet supportive, or polite yet opposed, so generic
sentiment is not stance. Every matched cue is recorded so any label can be
traced back to the exact phrases that produced it.
"""

import re

# Each entry: (regex, weight). Weights reflect how unambiguous the cue is.
# All patterns are matched case-insensitively against the raw comment text.

OPPOSE_PATTERNS = [
    # explicit performative opposition
    (r"\b(?:i|we)\s+(?:\w+\s+){0,2}?(?:strongly|respectfully|firmly|vehemently|adamantly)?\s*oppose\b", 3),
    (r"\bwrit(?:e|ing)\s+(?:to\s+)?(?:strongly\s+)?(?:express\s+(?:my|our)\s+)?(?:opposition|oppose)", 3),
    (r"\b(?:strong|firm|respectful)\s+opposition\b", 3),
    (r"\bopposed?\s+to\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee|proposal|regulation|increase)", 3),
    (r"\b(?:i|we)\s+(?:am|are)\s+(?:strongly\s+)?against\s+(?:this|the)\b", 3),
    # calls for withdrawal / rejection
    (r"\b(?:withdraw|rescind|abandon|scrap|cancel|revoke)\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee|proposal|regulation|nprm)", 3),
    (r"\b(?:rule|fee|proposal)\s+(?:should|must)\s+(?:be\s+)?(?:withdrawn|rescinded|abandoned|rejected|scrapped)", 3),
    (r"\burge\s+(?:\w+\s+){0,4}?(?:to\s+)?(?:withdraw|rescind|reconsider|abandon|reject|not\s+(?:finalize|implement|proceed|adopt))", 3),
    (r"\b(?:do\s+not|don'?t)\s+(?:finalize|implement|adopt|impose|enact|proceed\s+with)\b", 2),
    (r"\breject\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee|proposal)", 3),
    # explicit non-support / disagreement
    (r"\b(?:do|does)\s+not\s+support\s+(?:this|the)\b", 3),
    (r"\bcannot\s+support\s+(?:this|the)\b", 3),
    (r"\bdisagree\s+with\s+(?:this|the)\b", 2),
    # requests to reconsider / reduce (softer but still opposed to rule as-is)
    (r"\breconsider\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee|proposal|regulation|increase|policy)", 2),
    (r"\b(?:urge|ask|request)\s+(?:\w+\s+){0,6}?to\s+reconsider\b", 2),
    (r"\b(?:substantially|significantly|drastically)?\s*(?:reduce|lower)\s+(?:this|the)\s+(?:proposed\s+)?fee", 2),
    (r"\bfee\s+(?:should|must)\s+(?:be\s+)?(?:substantially\s+|significantly\s+)?(?:reduced|lowered|eliminated|removed)", 2),
    # negative characterization of the rule itself
    (r"\b(?:this|the)\s+(?:proposed\s+)?(?:rule|fee|proposal|policy)\s+(?:is|would\s+be|will\s+be)\s+(?:\w+\s+){0,2}?(?:unfair|unjust|harmful|devastating|excessive|unreasonable|punitive|discriminatory|catastrophic|disastrous|counterproductive|misguided|cruel|unconscionable|prohibitive|arbitrary)", 2),
    (r"\b(?:deeply|gravely|seriously)\s+concern(?:ed)?\s+(?:about|by|regarding)\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee)", 2),
    (r"\bexpress\s+(?:my|our)\s+(?:\w+\s+){0,2}?(?:concern|concerns|dismay|alarm)\s+(?:about|regarding|over|with)\b", 1),
    (r"\bplease\s+(?:do\s+not|don'?t)\s+(?:impose|implement|adopt|finalize|enact)\b", 3),
    (r"\bthis\s+(?:rule|fee|proposal)\s+(?:would|will)\s+(?:destroy|devastate|kill|cripple|harm|hurt|ruin)\b", 2),
]

SUPPORT_PATTERNS = [
    # explicit performative support aimed at the rule
    (r"\b(?:i|we)\s+(?:\w+\s+){0,2}?(?:strongly|fully|wholeheartedly|enthusiastically)?\s*support\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee|proposal|regulation|increase|nprm)", 3),
    (r"\bin\s+(?:full|strong|complete)?\s*support\s+of\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee|proposal)", 3),
    (r"\b(?:i|we)\s+(?:agree|concur)\s+with\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee|proposal)", 3),
    (r"\b(?:i|we)\s+(?:applaud|commend|welcome|endorse)\s+(?:this|the)\b", 3),
    (r"\b(?:rule|fee|proposal|change|this)\s+is\s+(?:long\s+)?overdue\b", 2),
    (r"\bfee\s+should\s+be\s+(?:even\s+)?(?:higher|raised|increased)", 3),
    (r"\bplease\s+(?:finalize|implement|adopt|enact)\s+(?:this|the)\s+(?:proposed\s+)?(?:rule|fee)", 3),
    (r"\bfinalize\s+(?:this|the)\s+rule\s+as\s+proposed\b", 3),
    (r"\b(?:great|excellent|good|wonderful)\s+(?:rule|proposal|policy|idea)\b", 2),
    (r"\bthank\s+you\s+for\s+(?:proposing|introducing|putting\s+forward)\s+(?:this|the)\b", 2),
    (r"\b(?:this|the)\s+(?:rule|fee|proposal)\s+(?:is|would\s+be|will\s+be)\s+(?:\w+\s+){0,2}?(?:necessary|needed|beneficial|fair|justified|appropriate)\b", 2),
    (r"\bprotect(?:s|ing)?\s+american\s+(?:workers|jobs)\b.{0,80}\bsupport\b", 1),
    (r"\bfully\s+in\s+favor\s+of\b", 3),
]

_OPP = [(re.compile(p, re.I), w) for p, w in OPPOSE_PATTERNS]
_SUP = [(re.compile(p, re.I), w) for p, w in SUPPORT_PATTERNS]


def classify(text: str):
    """Return (label, oppose_score, support_score, oppose_cues, support_cues)."""
    if not text or not text.strip():
        return "unanalyzable", 0, 0, [], []
    o_score, s_score = 0, 0
    o_cues, s_cues = [], []
    for rx, w in _OPP:
        m = rx.search(text)
        if m:
            o_score += w
            o_cues.append(m.group(0).strip())
    for rx, w in _SUP:
        m = rx.search(text)
        if m:
            s_score += w
            s_cues.append(m.group(0).strip())
    if o_score == 0 and s_score == 0:
        return "neutral/unclear", 0, 0, [], []
    if o_score > s_score:
        return "oppose", o_score, s_score, o_cues, s_cues
    if s_score > o_score:
        return "support", o_score, s_score, o_cues, s_cues
    return "neutral/unclear", o_score, s_score, o_cues, s_cues
