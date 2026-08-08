# llm/rag/clean.py
"""Clean scraped web text and tag chunks by topic before indexing.

Written for raw site scrapes, where the same navigation menu repeats on every
page. Indexed as-is, those menu fragments dominate retrieval: a query for fees
once came back with "B.Tech.(Lateral Entry) M.Tech Working Professionals Hostel
Admission..." three times over, and the brain correctly reported that it had no
fee data. Harmless on hand-written corpora, so it always runs.

Two passes fix it:
  1. strip_boilerplate() drops short lines that repeat across the document
  2. topic_for() tags each chunk by content, so the retriever's topic filter
     has something real to match
"""
import re
from collections import Counter

# A short line repeated this many times across the document is navigation
# chrome, not content. Long lines are never dropped -- a repeated paragraph
# is far more likely to be genuine duplicated content.
REPEAT_THRESHOLD = 4
MAX_BOILERPLATE_LEN = 70

# Scored, not first-match. Every chunk is counted against every pattern and the
# highest score wins.
#
# First-match ordering was wrong here: the placements section is full of
# amounts ("24.2 lakh rupees", "4.3 crore"), so a generic money term in the
# `fees` pattern captured most placement chunks before `placements` was ever
# tested. Deliberately, neither "rupees" nor "lakh" appears below -- money
# words are evidence of nothing on their own.
TOPIC_PATTERNS = [
    ("fees", r"\b(fee|fees|tuition|scholarship|studentship|waiver|exemption|concession|payment|refund|deposit|loan|mess charges|hostel fee)\b"),
    ("placements", r"\b(placement|placements|placed|recruit\w*|salary|package|packages|lpa|ppo|pre-placement|internship|career|offers?)\b"),
    ("requirements", r"\b(eligibility|eligible|cut ?off|closing rank|opening rank|minimum marks|criteria|qualif\w*|entrance|jee|josaa|gate|cat|percentile|reservation|obc|ews|pwd|category|counselling|admission process)\b"),
    ("seats", r"\b(seat|seats|intake|vacanc\w+|quota|allotment|matrix|b\.?tech|m\.?tech|mba|dual degree|branch|branches|course|courses|programme|program|department|discipline|specialisation|specialization)\b"),
]


def strip_boilerplate(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    counts = Counter(ln for ln in lines if ln)

    kept, previous = [], None
    for line in lines:
        if not line:
            previous = None
            continue
        # Site-wide navigation chrome.
        if len(line) <= MAX_BOILERPLATE_LEN and counts[line] >= REPEAT_THRESHOLD:
            continue
        # Immediate repetition, e.g. "Training & Placement" three times in a row.
        if line == previous:
            continue
        kept.append(line)
        previous = line

    return "\n".join(kept)


def topic_for(chunk: str, default: str = "general") -> str:
    """Tag a chunk with the topic whose vocabulary it uses most.

    Deliberately NOT extended with institution.yaml's `domain_terms`: those are
    speech-to-text repair hints, and a list like "JEE, JoSAA, B.Tech, M.Tech"
    mixes exam names with course names. Counting them here would file
    course-listing chunks under `requirements`. The generic vocabulary below
    (entrance, criteria, eligibility, percentile, counselling) already catches
    admission material at any institution.
    """
    lowered = chunk.lower()
    best, best_score = default, 0
    for topic, pattern in TOPIC_PATTERNS:
        score = len(re.findall(pattern, lowered))
        if score > best_score:
            best, best_score = topic, score
    return best


def is_useful(chunk: str, min_chars: int = 80, min_unique_ratio: float = 0.5) -> bool:
    """Reject chunks that survived cleaning but are still mostly repetition."""
    stripped = chunk.strip()
    if len(stripped) < min_chars:
        return False
    words = re.findall(r"\w+", stripped.lower())
    if len(words) < 12:
        return False
    return len(set(words)) / len(words) >= min_unique_ratio
