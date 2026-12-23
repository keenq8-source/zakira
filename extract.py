"""Zakira rule-based capture — deterministic, no model, no network.

``extract_facts(text)`` returns the sentences in a user message that state a
preference or a decision. High precision on purpose: a missed fact is cheap
(the agent can still store it with the tool), a junk fact pollutes recall.
"""

from __future__ import annotations

import re

_SENT_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")
_QUESTION_STARTS = (
    "do ", "does ", "did ", "can ", "could ", "would ", "should ", "are ", "is ", "was ",
    "were ", "what ", "how ", "why ", "when ", "where ", "who ", "which ", "will ", "shall ",
    "هل ", "ما ", "ماذا ", "كيف ", "لماذا ", "متى ", "أين ", "من ",
)

# A cue has to appear near the start of the sentence to count.
CUE_MAX_POS = 60

EN_CUES = (
    "i like", "i love", "i prefer", "i hate", "i don't like", "i dislike", "i do not like",
    "my favourite", "my favorite", "from now on", "always use", "never use",
    "don't use", "do not use", "remember that", "i want you to", "please always",
    "i'm allergic", "i am allergic", "my birthday", "my name is", "call me",
    "i always", "i never",
)

AR_CUES = (
    "أفضل", "أحب", "أكره", "لا أحب", "من الآن", "من الحين", "تذكر أن",
    "اسمي", "عيد ميلادي", "أريدك أن", "أريد أن", "لا تستخدم", "استخدم دائما",
)

AGREEMENT = re.compile(
    r"^(i like (that|it|this)|i love (that|it|this)|sounds good|that'?s (nice|great|good|fine)|"
    r"nice|great|ok|okay|yes|yeah|no|nope|thanks|thank you|sure|cool|perfect|agreed|alright|"
    r"تمام|حلو|زين|أوكي|اوكي|ممتاز|شكرا|شكراً)\b",
    re.IGNORECASE,
)

# "I like that, sounds good" → the cue is followed only by a demonstrative.
_DEMONSTRATIVE_ONLY = re.compile(
    r"\b(i like|i love|i prefer)\s+(that|it|this|those|these)\b[\s,.;!]*$", re.IGNORECASE
)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text or "") if s and s.strip()]


def _has_cue(low: str) -> bool:
    head = low[:CUE_MAX_POS]
    return any(c in head for c in EN_CUES) or any(c in head for c in AR_CUES)


def extract_facts(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for sent in _sentences(text):
        s = sent.strip(" \t,;:")
        if not s:
            continue
        if s.endswith("?") or s.endswith("؟"):
            continue
        low = s.lower()
        if not _has_cue(low):
            continue
        if AGREEMENT.match(low):
            continue
        if _DEMONSTRATIVE_ONLY.search(s):
            continue
        if any(low.startswith(q) for q in _QUESTION_STARTS):
            continue
        if len(s.split()) < 3:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out
