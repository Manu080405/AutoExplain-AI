"""Grounding checks for generated text (template OR LLM).

The assistant layer is only allowed to restate recorded results. Before any
generated paragraph is returned it is checked against the FactSheet:

  1. every citation like [F07] must refer to a fact that exists;
  2. every number in the text must match a number present in the facts,
     allowing for rounding (0.8117 may appear as 0.81, 81.2% or 81.17%).

A violation does not silently pass: callers either retry, fall back to the
deterministic template, or report the violation. This is a guard against
fabricated figures -- it cannot verify that a *qualitative* claim is correct,
which is why the prompt also restricts the model to the supplied facts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Set, Tuple

CITE_RE = re.compile(r"\[F(\d+)\]")
_LIST_ORDINAL_RE = re.compile(r"(?m)^\s*\d+[.)]\s")
NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(%?)")


def strip_citations(text: str) -> str:
    return CITE_RE.sub("", text)


def extract_numbers(text: str) -> List[Tuple[float, bool, int]]:
    """Return (value, is_percent, decimals) for each number in `text`,
    ignoring citation tokens and numbered-list markers."""
    clean = _LIST_ORDINAL_RE.sub("", strip_citations(text))
    out = []
    for m in NUM_RE.finditer(clean):
        raw = m.group(0)
        pct = raw.endswith("%")
        token = raw.rstrip("%")
        decimals = len(token.split(".")[1]) if "." in token else 0
        out.append((float(token), pct, decimals))
    return out


def flatten_numbers(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from flatten_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from flatten_numbers(v)


def _matches(value: float, pct: bool, decimals: int, allowed: Iterable[float]) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for n in allowed:
        if pct:
            if abs(value - 100.0 * n) <= tol:
                return True
        else:
            if abs(value - n) <= tol:
                return True
    return False


@dataclass
class GroundingReport:
    ok: bool
    unknown_citations: List[str] = field(default_factory=list)
    ungrounded_numbers: List[str] = field(default_factory=list)
    uncited_numeric_sentences: List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "ok": self.ok,
            "unknown_citations": self.unknown_citations,
            "ungrounded_numbers": self.ungrounded_numbers,
            "uncited_numeric_sentences": self.uncited_numeric_sentences,
        }


def fact_numbers(fact) -> List[float]:
    """Every number a fact asserts: its structured data plus the numbers in its text."""
    nums = list(flatten_numbers(fact.data))
    for value, is_pct, _ in extract_numbers(fact.text):
        nums.append(value / 100.0 if is_pct else value)
    return nums


def verify_grounding(text: str, fact_sheet) -> GroundingReport:
    """Line by line:
      * a line that cites facts may only use numbers found in THOSE facts
        (so "99% accurate [F04]" fails even if some unrelated fact happens
        to contain 0.986);
      * a line with numbers but no citation is checked against the whole
        sheet and reported in `uncited_numeric_sentences`.
    """
    by_id = {f.id: f for f in fact_sheet.facts}
    global_allowed: Set[float] = set(fact_sheet.all_numbers())
    unknown: List[str] = []
    bad: List[str] = []
    uncited: List[str] = []

    for line in text.split("\n"):
        cites = [f"F{int(n):02d}" for n in CITE_RE.findall(line)]
        for raw_n, cid in zip(CITE_RE.findall(line), cites):
            if cid not in by_id:
                unknown.append(f"F{raw_n}")
        known = [by_id[c] for c in cites if c in by_id]
        if known:
            allowed: Set[float] = set()
            for f in known:
                allowed.update(fact_numbers(f))
        else:
            allowed = global_allowed
            if line.strip() and extract_numbers(line):
                uncited.append(line.strip()[:120])
        for value, pct, decimals in extract_numbers(line):
            if not _matches(value, pct, decimals, allowed):
                bad.append(f"{value:g}{'%' if pct else ''}")

    return GroundingReport(
        ok=not unknown and not bad,
        unknown_citations=sorted(set(unknown)),
        ungrounded_numbers=sorted(set(bad)),
        uncited_numeric_sentences=uncited,
    )
