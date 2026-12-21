"""Builds the FactSheet: the single source of truth for every sentence the
module (or an LLM) is allowed to say.

Each Fact has a stable `key` (used by templates), a sequential citation `id`
(F01, F02, ...), a human-readable `text`, and machine-readable `data`. Facts
come from three places, recorded in `source`:

  * a bundle file (run_summary.json, test_evaluation.json, ...) -- restated,
  * "computed"  -- derived deterministically here (per-class recall from the
                   confusion matrix, Wilson interval, CV-vs-test gap, ...),
  * "explanation" -- from this module's own SHAP/occlusion run.

Risk flags are plain rules over YAML thresholds, never model judgement.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .grounding import fact_numbers


def f4(x: float) -> str:
    return f"{x:.4f}"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


@dataclass
class Fact:
    id: str
    key: str
    category: str
    text: str
    data: Dict[str, Any] = field(default_factory=dict)
    source: str = "computed"
    severity: Optional[str] = None  # None | "info" | "notice" | "warning" | "critical"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "key": self.key, "category": self.category, "text": self.text,
            "data": self.data, "source": self.source, "severity": self.severity,
        }


class FactSheet:
    def __init__(self) -> None:
        self.facts: List[Fact] = []
        self._by_key: Dict[str, Fact] = {}

    def add(self, key, category, text, data=None, source="computed", severity=None) -> Fact:
        if key in self._by_key:
            raise ValueError(f"Duplicate fact key {key!r}")
        fact = Fact(f"F{len(self.facts) + 1:02d}", key, category, text, data or {}, source, severity)
        self.facts.append(fact)
        self._by_key[key] = fact
        return fact

    def get(self, key: str) -> Optional[Fact]:
        return self._by_key.get(key)

    def cite(self, *keys: str) -> str:
        return "".join(f"[{self._by_key[k].id}]" for k in keys if k in self._by_key)

    def by_category(self, category: str) -> List[Fact]:
        return [f for f in self.facts if f.category == category]

    def keys_with_prefix(self, prefix: str) -> List[str]:
        return [f.key for f in self.facts if f.key.startswith(prefix)]

    def all_numbers(self) -> List[float]:
        nums: List[float] = []
        for f in self.facts:
            nums.extend(fact_numbers(f))
        return nums

    def to_list(self) -> List[Dict[str, Any]]:
        return [f.to_dict() for f in self.facts]

    def render_for_prompt(self, facts: Optional[List[Fact]] = None) -> str:
        return "\n".join(f"[{f.id}] {f.text}" for f in (facts if facts is not None else self.facts))


def wilson_interval(p: float, n: int, z: float = 1.96):
    if n <= 0:
        return (float("nan"), float("nan"))
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def per_class_from_confusion(cm: np.ndarray, classes: List[Any]) -> List[Dict[str, Any]]:
    out = []
    for j, c in enumerate(classes):
        tp = float(cm[j, j])
        col, row = float(cm[:, j].sum()), float(cm[j, :].sum())
        out.append({
            "class": c, "support": int(row),
            "precision": tp / col if col else 0.0,
            "recall": tp / row if row else 0.0,
        })
    return out


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def build_facts(
    bundle,
    thresholds: Dict[str, float],
    class_labels: Optional[Dict[Any, str]] = None,
    explanation: Optional[Dict[str, Any]] = None,
) -> FactSheet:
    fs = FactSheet()
    rs = bundle.run_summary
    lab = lambda c: (class_labels or {}).get(c, f"class {c}")  # noqa: E731
    pm = rs.get("primary_metric", "accuracy")
    best = bundle.best_model_name
    row = bundle.best_leaderboard_row()

    # ---------------------------------------------------------------- model
    members = rs.get("best_members") or []
    fs.add(
        "model.name", "model",
        f"The selected model is {best}"
        + (f", {'an' if str(row['family'])[0].lower() in 'aeiou' else 'a'} {row['family']} model" if row.get("family") else "")
        + (f" combining {', '.join(members)}" if members else "")
        + f". It was {'tuned' if rs.get('best_tuned') else 'used with default hyper-parameters (not tuned)'}.",
        {"model": best, "members": members, "tuned": bool(rs.get("best_tuned"))}, "run_summary.json",
    )
    fs.add(
        "model.data", "model",
        f"Training used {rs.get('n_train')} rows and {rs.get('n_features')} features; the held-out test set has "
        f"{rs.get('n_test')} rows. {rs.get('models_screened')} algorithms were screened and "
        f"{rs.get('models_finalists')} reached the finalist stage.",
        {k: rs.get(k) for k in ("n_train", "n_features", "n_test", "models_screened", "models_finalists")},
        "run_summary.json",
    )
    if rs.get("refit_on_train_and_test") is False:
        fs.add(
            "model.holdout", "model",
            "The final model was not refit on the test data, so the test metrics are a genuine hold-out estimate.",
            {"refit_on_train_and_test": False}, "run_summary.json",
        )

    # ---------------------------------------------------------- performance
    tm = rs.get("best_test_metrics") or {}
    if tm:
        fs.add(
            "perf.test", "performance",
            "On the held-out test set the model scored " + ", ".join(f"{k} {f4(v)}" for k, v in tm.items()) + ".",
            dict(tm), "run_summary.json",
        )
    n_test = rs.get("n_test")
    if tm.get(pm) is not None and n_test:
        lo, hi = wilson_interval(tm[pm], int(n_test), thresholds.get("ci_z", 1.96))
        fs.add(
            "perf.ci", "performance",
            f"With only {n_test} test rows, the 95% interval for test {pm} is {pct(lo)} to {pct(hi)}; small "
            f"differences between models are within this uncertainty.",
            {"metric": pm, "lower": lo, "upper": hi, "n_test": n_test}, "computed",
        )
    te = bundle.test_evaluation
    per_class: List[Dict[str, Any]] = []
    if te.get("confusion_matrix") and te.get("classes"):
        cm = np.array(te["confusion_matrix"], dtype=float)
        classes = te["classes"]
        per_class = per_class_from_confusion(cm, classes)
        for pc in per_class:
            fs.add(
                f"perf.class.{pc['class']}", "performance",
                f"For {lab(pc['class'])} ({pc['support']} test rows) precision is {pct(pc['precision'])} and "
                f"recall is {pct(pc['recall'])}.",
                pc, "test_evaluation.json",
            )
        errors = int(cm.sum() - np.trace(cm))
        fs.add(
            "perf.errors", "performance",
            f"The model made {errors} errors out of {int(cm.sum())} test predictions.",
            {"errors": errors, "total": int(cm.sum()), "confusion_matrix": te["confusion_matrix"]},
            "test_evaluation.json",
        )
        if cm.shape == (2, 2):
            fn, fp = int(cm[1, 0]), int(cm[0, 1])
            fs.add(
                "perf.error_types", "performance",
                f"{fn} actual {lab(classes[1])} cases were predicted as {lab(classes[0])} (missed), and {fp} actual "
                f"{lab(classes[0])} cases were predicted as {lab(classes[1])} (false alarms).",
                {"missed_positive": fn, "false_alarms": fp}, "test_evaluation.json",
            )
        # consistency between the CM we recompute from and the stored report
        rep = te.get("classification_report", {})
        for pc in per_class:
            stored = rep.get(str(pc["class"]), {})
            if stored and abs(stored.get("recall", pc["recall"]) - pc["recall"]) > 1e-6:
                bundle.warnings.append(
                    f"test_evaluation.json is internally inconsistent for {lab(pc['class'])}: "
                    f"stored recall differs from recall implied by the confusion matrix."
                )

    # ----------------------------------------------------------- validation
    cv_mean, cv_std = row.get(f"cv_{pm}_mean"), row.get(f"cv_{pm}_std")
    if cv_mean is None:
        cv_mean, cv_std = rs.get("best_cv_score"), rs.get("best_cv_std")
    if cv_mean is not None:
        fs.add(
            "val.cv", "validation",
            f"Cross-validated {pm} was {f4(cv_mean)} (standard deviation {f4(cv_std or 0.0)} across folds).",
            {"metric": pm, "cv_mean": cv_mean, "cv_std": cv_std}, "run_summary.json",
        )
    base = rs.get("baseline_cv_score")
    if base is not None and cv_mean is not None:
        fs.add(
            "val.baseline", "validation",
            f"A majority-class baseline scores {f4(base)} {pm}; the model improves on it by {f4(cv_mean - base)}.",
            {"baseline": base, "lift": cv_mean - base}, "run_summary.json",
        )
    if cv_mean is not None and tm.get(pm) is not None:
        gap = tm[pm] - cv_mean
        fs.add(
            "val.cv_test_gap", "validation",
            f"Test {pm} ({f4(tm[pm])}) is {f4(abs(gap))} {'higher' if gap >= 0 else 'lower'} than cross-validated {pm} ({f4(cv_mean)}).",
            {"gap": gap, "test": tm[pm], "cv": cv_mean}, "computed",
        )
    train_val = row.get(f"train_{pm}_mean")
    if train_val is not None and cv_mean is not None:
        og = train_val - cv_mean
        fs.add(
            "val.overfit", "validation",
            f"The train/validation gap is {f4(og)}: training {pm} ({f4(train_val)}) exceeds cross-validated {pm} "
            f"({f4(cv_mean)}); a large gap indicates overfitting.",
            {"train": train_val, "cv": cv_mean, "overfit_gap": og}, "leaderboard.csv",
        )

    # ------------------------------------------------------------ selection
    lb = bundle.leaderboard
    if not lb.empty and row.get("family") == "ensemble" and cv_mean is not None:
        singles = lb[lb["family"] != "ensemble"].sort_values("rank") if "rank" in lb else lb[lb["family"] != "ensemble"]
        if not singles.empty:
            s = singles.iloc[0]
            margin = cv_mean - float(s[f"cv_{pm}_mean"])
            fs.add(
                "sel.ensemble_margin", "selection",
                f"The ensemble beat the best single model ({s['algorithm']}) by {f4(margin)} cross-validated {pm}; "
                f"the ensemble's fold standard deviation is {f4(cv_std or 0.0)}.",
                {"single": s["algorithm"], "margin": margin, "cv_std": cv_std}, "leaderboard.csv",
            )
    sr = bundle.selection_report
    for name in (members or [best]):
        sc = (sr.get("scores") or {}).get(name)
        if sc:
            reasons = [_clean(r) for r in sc.get("reasons", [])[:2]]
            fs.add(
                f"sel.reason.{name}", "selection",
                f"{name} had a rule-based suitability score of {sc['score']:g}: " + " ".join(reasons),
                {"model": name, "score": sc["score"], "reasons": reasons}, "selection_report.json",
            )
    elim = bundle.training_results.get("eliminated") or []
    if elim:
        fs.add(
            "sel.eliminated", "selection",
            f"{len(elim)} algorithms were eliminated during screening: "
            + ", ".join(f"{e['algorithm']} (screen score {e['screen_accuracy']:.4f})" for e in elim) + ".",
            {"eliminated": [e["algorithm"] for e in elim], "count": len(elim)}, "training_results.json",
        )
    for i, w in enumerate(rs.get("warnings") or []):
        fs.add(f"sel.warning.{i}", "selection", f"Training warning: {_clean(w)}", {"warning": w}, "run_summary.json", "notice")

    # ---------------------------------------------------- explanation drivers
    if explanation:
        method = explanation["method"]
        fs.add(
            "drv.method", "drivers",
            ("Feature contributions were computed with SHAP (permutation explainer); they are additive, so a "
             "prediction equals the base rate plus the sum of its contributions."
             if explanation["additive"] else
             "Feature contributions were computed by occlusion (replacing each feature with background values); "
             "they are approximate and not exactly additive."),
            {"method": method, "additive": explanation["additive"]}, "explanation",
        )
        top_src = explanation["source_importance"][: explanation["top_n"]]
        fs.add(
            "drv.sources", "drivers",
            "Most influential input columns (mean absolute effect on predicted probability): "
            + ", ".join(f"{s['source']} ({s['importance']:.3f})" for s in top_src) + ".",
            {"sources": top_src}, "explanation",
        )
        for s in top_src[:5]:
            d = s["direction"]
            name = d.get("via_feature") or s["source"]
            verb = {"raises": "increases", "lowers": "decreases"}.get(d["direction"], d["direction"])
            tverb = {"raises": "increase", "lowers": "decrease"}.get(d["direction"], d["direction"])
            if d["kind"] == "binary":
                desc = f"when {name} is present, the predicted probability {verb} by {abs(d['delta_when_present']):.3f} on average"
            elif d["direction"] in ("raises", "lowers"):
                desc = f"higher {name} values tend to {tverb} the predicted probability (rank correlation {d['rank_correlation']:.2f})"
            elif d["kind"] == "multiclass":
                desc = f"{s['source']} affects several classes; see per-class attributions"
            else:
                desc = f"{name} has a mixed, non-monotonic effect"
            fs.add(f"drv.dir.{s['source']}", "drivers", f"Direction for {s['source']}: {desc}.", {"source": s["source"], **d}, "explanation")
        top = explanation["feature_importance"][: explanation["top_n"]]
        fs.add(
            "drv.features", "drivers",
            "Most influential individual features: " + ", ".join(f"{t['feature']} ({t['importance']:.3f})" for t in top) + ".",
            {"features": top}, "explanation",
        )
        for loc in explanation.get("local", []):
            contribs = "; ".join(f"{c['feature']}={c['value']:.3g} ({c['contribution']:+.3f})" for c in loc["top_contributions"][:3])
            fs.add(
                f"loc.{loc['row']}", "local",
                f"Test row {loc['row']}: the model predicted {lab(loc['predicted'])}; its probability for "
                f"{lab(loc['target'])} is {loc['probability']:.3f} (base rate {loc['base_value']:.3f})"
                + (f", actual {lab(loc['actual'])}" if loc.get("actual") is not None else "")
                + f". Largest contributions: {contribs}.",
                {k: loc[k] for k in ("row", "probability", "base_value")}, "explanation",
            )
        fs.add(
            "caveat.shap", "caveat",
            "These explanations describe how the model uses its inputs, not causal effects in the real world. "
            "Feature values shown for individual rows are in preprocessed units (e.g. scaled), not original raw values.",
            {}, "explanation",
        )

    # ----------------------------------------------------------- risk flags
    th = thresholds
    for pc in per_class:
        if pc["recall"] < th["minority_recall_warn"]:
            fs.add(
                f"risk.low_recall.{pc['class']}", "risk",
                f"Recall for {lab(pc['class'])} is {pct(pc['recall'])}, below the {pct(th['minority_recall_warn'])} "
                f"warning level: the model misses a large share of these cases.",
                {"class": pc["class"], "recall": pc["recall"], "threshold": th["minority_recall_warn"]},
                "computed", "warning",
            )
    if train_val is not None and cv_mean is not None:
        og = train_val - cv_mean
        if og > th["overfit_gap_warn"]:
            fs.add("risk.overfit", "risk", f"Overfitting warning: training {pm} exceeds cross-validated {pm} by {f4(og)}.",
                   {"overfit_gap": og}, "computed", "warning")
        elif og > th["overfit_gap_notice"]:
            fs.add("risk.overfit", "risk",
                   f"Moderate train/validation gap: training {pm} exceeds cross-validated {pm} by {f4(og)}, "
                   f"above the {f4(th['overfit_gap_notice'])} notice level but below the {f4(th['overfit_gap_warn'])} warning level.",
                   {"overfit_gap": og}, "computed", "notice")
    if cv_mean is not None and tm.get(pm) is not None and cv_std:
        if abs(tm[pm] - cv_mean) > th["cv_test_gap_sigma"] * cv_std:
            fs.add("risk.cv_test_gap", "risk",
                   f"Test {pm} is more than {th['cv_test_gap_sigma']:g} fold standard deviations away from cross-validated {pm}.",
                   {"gap": tm[pm] - cv_mean}, "computed", "warning")
    if n_test and int(n_test) < th["small_test_set"]:
        fs.add("risk.small_test", "risk",
               f"The test set has only {n_test} rows (below {int(th['small_test_set'])}), so test metrics are noisy.",
               {"n_test": n_test}, "computed", "notice")
    if base is not None and cv_mean is not None and (cv_mean - base) < th["baseline_lift_low"]:
        fs.add("risk.low_lift", "risk", f"The model improves on the majority-class baseline by only {f4(cv_mean - base)}.",
               {"lift": cv_mean - base}, "computed", "warning")
    if (bundle.selection_report.get("context") or {}).get("imbalanced"):
        fs.add("risk.imbalance", "risk", "The training data is flagged as class-imbalanced; accuracy alone can be misleading.",
               {}, "selection_report.json", "notice")
    if explanation:
        srcs = explanation["source_importance"]
        total = sum(s["importance"] for s in srcs) or 1.0
        if srcs and srcs[0]["importance"] / total > th["dominant_feature_share"]:
            share = srcs[0]["importance"] / total
            fs.add("risk.dominant", "risk",
                   f"{srcs[0]['source']} accounts for {pct(share)} of total attribution; predictions depend heavily on one input.",
                   {"source": srcs[0]["source"], "share": share}, "computed", "notice")
        rep = explanation.get("reproduction") or {}
        if rep.get("status") == "mismatch":
            fs.add("risk.reproduction", "risk",
                   f"The loaded model does NOT reproduce the reported test results ({rep['detail']}); the model, "
                   f"features or preprocessing differ from the training run, so explanations may not describe the reported model.",
                   {"status": "mismatch"}, "computed", "critical")
        elif rep.get("status") == "reproduced":
            fs.add("val.reproduction", "validation",
                   "Re-scoring the loaded model on the supplied test data reproduces the reported test accuracy and confusion matrix exactly.",
                   {"status": "reproduced"}, "computed")
    return fs
