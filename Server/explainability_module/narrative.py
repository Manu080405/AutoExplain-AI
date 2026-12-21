"""Turns a FactSheet into prose.

Two modes, same guarantees:

  * template -- deterministic; every sentence is assembled from facts and
                carries its citations. Works offline, no LLM.
  * llm      -- an optional, caller-supplied client writes the prose. It sees
                ONLY the numbered facts, must cite them, and its output is run
                through verify_grounding(). On a violation it gets one
                corrective retry; if that also fails the deterministic
                template is returned instead and the violations are recorded.
                A fabricated number therefore never reaches the user.

The LLM is a *writer*, never a source of truth. The module ships no provider
code: pass any object with `complete(system: str, user: str) -> str`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Protocol

from .facts import FactSheet
from .grounding import GroundingReport, verify_grounding


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


SYSTEM_PROMPT = (
    "You write explanations of a trained machine-learning model for a non-expert reader.\n"
    "RULES:\n"
    "1. Use ONLY the numbered facts provided. Do not use outside knowledge or add any number that is not in a fact.\n"
    "2. After every sentence that states a result, cite its fact id in square brackets, e.g. [F03].\n"
    "3. Never claim causation: feature contributions describe model behaviour, not real-world cause and effect.\n"
    "4. If the facts do not answer something, say that it is not available in the recorded results.\n"
    "5. Mention any fact whose severity is warning or critical."
)


def _join(*parts: str) -> str:
    return " ".join(p for p in parts if p).strip()


def template_narrative(fs: FactSheet) -> str:
    c = fs.cite
    g = fs.get
    sections: List[str] = []

    # -- critical warnings first
    crit = [f for f in fs.facts if f.severity == "critical"]
    if crit:
        sections.append("## Critical warning\n" + "\n".join(f"- {f.text} [{f.id}]" for f in crit))

    # -- summary
    s = []
    if g("model.name"):
        s.append(f"{g('model.name').text} {c('model.name')}")
    if g("model.data"):
        s.append(f"{g('model.data').text} {c('model.data')}")
    if g("perf.test"):
        s.append(f"{g('perf.test').text} {c('perf.test')}")
    if g("val.baseline"):
        s.append(f"{g('val.baseline').text} {c('val.baseline')}")
    if g("perf.ci"):
        s.append(f"{g('perf.ci').text} {c('perf.ci')}")
    sections.append("## Summary\n" + _join(*s))

    # -- how it was chosen
    sel = []
    for k in fs.keys_with_prefix("sel.reason."):
        sel.append(f"{g(k).text} {c(k)}")
    for k in ("sel.ensemble_margin", "sel.eliminated"):
        if g(k):
            sel.append(f"{g(k).text} {c(k)}")
    for k in fs.keys_with_prefix("sel.warning."):
        sel.append(f"{g(k).text} {c(k)}")
    if sel:
        sections.append("## How the model was chosen\n" + "\n".join(f"- {x}" for x in sel))

    # -- performance
    perf = [f"- {g(k).text} {c(k)}" for k in fs.keys_with_prefix("perf.class.")]
    for k in ("perf.errors", "perf.error_types"):
        if g(k):
            perf.append(f"- {g(k).text} {c(k)}")
    if perf:
        sections.append("## Performance and where it fails\n" + "\n".join(perf))

    # -- drivers
    if g("drv.method"):
        d = [f"- {g('drv.method').text} {c('drv.method')}"]
        for k in ("drv.sources", "drv.features"):
            if g(k):
                d.append(f"- {g(k).text} {c(k)}")
        for k in fs.keys_with_prefix("drv.dir."):
            d.append(f"- {g(k).text} {c(k)}")
        sections.append("## What drives predictions\n" + "\n".join(d))
        loc = [f"- {g(k).text} {c(k)}" for k in fs.keys_with_prefix("loc.")]
        if loc:
            sections.append("## Individual predictions examined\n" + "\n".join(loc))

    # -- reliability
    rel = [f"- {g(k).text} {c(k)}" for k in ("val.cv", "val.cv_test_gap", "val.overfit", "val.reproduction") if g(k)]
    risks = [f for f in fs.facts if f.key.startswith("risk.") and f.severity != "critical"]
    rel += [f"- **{f.severity.upper()}**: {f.text} [{f.id}]" for f in risks]
    if rel:
        sections.append("## Reliability checks and risks\n" + "\n".join(rel))

    if g("caveat.shap"):
        sections.append(f"## How to read this\n{g('caveat.shap').text} {c('caveat.shap')}")
    return "\n\n".join(sections)


def _llm_user_prompt(fs: FactSheet, task: str, facts=None, violations: Optional[GroundingReport] = None) -> str:
    prompt = f"FACTS:\n{fs.render_for_prompt(facts)}\n\nTASK: {task}"
    if violations is not None:
        prompt += (
            "\n\nYour previous answer was rejected. Problems: "
            f"unknown citations={violations.unknown_citations}, numbers not found in the facts="
            f"{violations.ungrounded_numbers}. Rewrite using only numbers that appear in the facts."
        )
    return prompt


class _SubSheet:
    """The retrieved subset of facts; grounding for a Q&A answer is checked
    against only the facts the model was actually shown."""

    def __init__(self, facts):
        self.facts = list(facts)

    def all_numbers(self):
        return FactSheet.all_numbers(self)


def grounded_llm_text(
    llm: LLMClient, fs: FactSheet, task: str, fallback: str, facts=None, max_retries: int = 1
) -> Dict[str, Any]:
    """Call the LLM, verify, retry with feedback, else fall back."""
    report: Optional[GroundingReport] = None
    check_sheet = fs if facts is None else _SubSheet(facts)
    for attempt in range(max_retries + 1):
        text = llm.complete(SYSTEM_PROMPT, _llm_user_prompt(fs, task, facts, report))
        report = verify_grounding(text, check_sheet)
        if report.ok:
            return {"text": text, "mode": "llm", "grounding": report.to_dict(), "attempts": attempt + 1}
    return {
        "text": fallback, "mode": "template_fallback", "grounding": report.to_dict(),
        "attempts": max_retries + 1,
        "rejected_llm_text": text,
    }


def build_narrative(fs: FactSheet, llm: Optional[LLMClient] = None) -> Dict[str, Any]:
    template = template_narrative(fs)
    if llm is None:
        return {"text": template, "mode": "template", "grounding": verify_grounding(template, fs).to_dict(), "attempts": 0}
    return grounded_llm_text(
        llm, fs,
        "Write a clear explanation of this model for a non-expert in short sections: summary, how it was chosen, "
        "how well it works and where it fails, what drives its predictions, and reliability risks.",
        fallback=template,
    )


# --------------------------------------------------------------- Q&A assistant
_INTENTS = {
    "performance": r"accura|perform|score|metric|auc|f1|precision|recall|error|wrong|miss|fail|confusion|correct",
    "validation": r"reliab|trust|confiden|sure|overfit|generali[sz]|baseline|cross|valid|stable|reproduc",
    "selection": r"why.*(chose|choose|chosen|select|pick)|select|chose|choose|ensemble|algorithm|eliminat|shortlist|compar",
    "drivers": r"import|driver|feature|influence|affect|factor|shap|explain|column|why|depend",
    "local": r"row|passenger|example|case|instance|individual|this prediction",
    "risk": r"risk|warn|limit|concern|cautio|careful|worr|weak|flaw|problem|issue|safe|bias|trust|dangerous|miss",
    "model": r"which model|what model|data|train|how many|rows|size",
    "caveat": r"caus|real.world",
}


def _tokens(s: str) -> set:
    return {t for t in re.findall(r"[a-z0-9_]+", s.lower()) if len(t) > 2}


def retrieve_facts(fs: FactSheet, question: str, k: int = 6):
    q = question.lower()
    q_tokens = _tokens(question)
    cats = {cat for cat, pat in _INTENTS.items() if re.search(pat, q)}
    scored = []
    for f in fs.facts:
        score = 0.0
        if f.category in cats:
            score += 3.0 if (f.category == "risk" and f.severity) else 2.0
        score += len(q_tokens & _tokens(f.text + " " + f.key)) * 0.5
        if f.severity in ("warning", "critical") and ("risk" in cats or "validation" in cats):
            score += 1.5
        elif f.severity == "notice" and "risk" in cats:
            score += 0.5
        if score > 0:
            scored.append((score, f))
    scored.sort(key=lambda t: (-t[0], t[1].id))
    return [f for _, f in scored[:k]], cats


def answer_question(fs: FactSheet, question: str, llm: Optional[LLMClient] = None, k: int = 6) -> Dict[str, Any]:
    facts, intents = retrieve_facts(fs, question, k)
    if not facts:
        cats = sorted({f.category for f in fs.facts})
        return {
            "question": question, "answer": "The recorded results do not contain information that answers this. "
            f"Topics available: {', '.join(cats)}.",
            "cited_facts": [], "mode": "no_evidence", "grounding": {"ok": True}, "intents": sorted(intents),
        }
    fallback = "Based on the recorded results:\n" + "\n".join(f"- {f.text} [{f.id}]" for f in facts)
    if llm is None:
        return {"question": question, "answer": fallback, "cited_facts": [f.id for f in facts],
                "mode": "template", "grounding": verify_grounding(fallback, fs).to_dict(), "intents": sorted(intents)}
    out = grounded_llm_text(llm, fs, f"Answer this question using only the facts above: {question}", fallback, facts=facts)
    return {"question": question, "answer": out["text"], "cited_facts": [f.id for f in facts],
            "mode": out["mode"], "grounding": out["grounding"], "intents": sorted(intents)}
