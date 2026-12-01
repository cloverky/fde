"""Top-5 중복 제거: 앞 순위 passage와 글자 2-gram이 80% 이상 겹치면 건너뛰고 다음 후보로 채운다."""
import re

THRESH = 0.8


def _bg(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def dedup(ordered_ids, text_of, k=5):
    out, sigs = [], []
    for c in ordered_ids:
        b = _bg(text_of(c))
        if any(len(b & s) / max(1, min(len(b), len(s))) >= THRESH for s in sigs):
            continue
        out.append(c)
        sigs.append(b)
        if len(out) == k:
            break
    return out
