"""Public entry point of the Explainability module (Module 4).

    eng = ExplainabilityEngine("training_output/")             # verifies + loads the bundle
    result = eng.explain(X_train, X_test, y_test, feature_provenance=prep["feature_provenance"])
    eng.explain_instance(X_test.iloc[0])
    eng.ask("Which features matter most?")
    eng.save("explanation/")

Read-only with respect to the model: it is only ever asked for predictions.
X_train is used solely as the reference ("background") distribution; nothing
is fitted. Same principle as the other modules:
    YAML decides -> Python executes -> provenance tracks -> logs record.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from .bundle import TrainingBundle, load_bundle
from .exceptions import ExplainConfigError, FeatureMismatchError, NotExplainedError
from .explainers import Attribution, aggregate_to_sources, compute_attribution, effect_direction, resolve_method
from .facts import FactSheet, build_facts
from .narrative import LLMClient, answer_question, build_narrative

_DEFAULTS = Path(__file__).parent / "config" / "default_explain.yaml"
_USER_KEYS = {
    "method", "random_state", "background_size", "max_explain_samples", "max_evals_factor",
    "top_n_features", "n_error_examples", "rows", "class_labels", "target_class", "thresholds",
}


def _load_defaults() -> Dict[str, Any]:
    with open(_DEFAULTS, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class ExplainabilityEngine:
    def __init__(
        self,
        bundle_path: Any,
        config: Optional[Dict[str, Any]] = None,
        llm: Optional[LLMClient] = None,
        strict_integrity: bool = True,
        allow_unverified_model: bool = False,
    ):
        self.bundle: TrainingBundle = load_bundle(
            bundle_path, strict_integrity=strict_integrity, allow_unverified_model=allow_unverified_model
        )
        self.config = _load_defaults()
        for section in ("explain", "thresholds"):
            self.config[section].update((config or {}).get(section, {}))
        self.llm = llm
        self.result_: Optional[Dict[str, Any]] = None
        self.fact_sheet_: Optional[FactSheet] = None
        self._background: Optional[pd.DataFrame] = None
        self._provenance: Optional[List[Dict[str, Any]]] = None
        self._cfg_used: Optional[Dict[str, Any]] = None
        self._class_labels: Dict[Any, str] = {}

    # ------------------------------------------------------------ helpers
    def _align(self, X: pd.DataFrame, name: str) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise FeatureMismatchError(f"{name} must be a pandas DataFrame with named columns.")
        expected = self.bundle.feature_names or list(X.columns)
        missing = [c for c in expected if c not in X.columns]
        extra = [c for c in X.columns if c not in expected]
        if missing or extra:
            raise FeatureMismatchError(
                f"{name} does not match the model's training features. missing={missing}, unexpected={extra}. "
                f"Pass the preprocessed (final) feature matrix the model was trained on."
            )
        out = X.loc[:, expected]
        bad = [c for c in expected if not pd.api.types.is_numeric_dtype(out[c])]
        if bad:
            raise FeatureMismatchError(f"{name} has non-numeric columns {bad}; pass the preprocessed matrix.")
        return out.astype(float).reset_index(drop=True)

    def _check_reproduction(self, X_test: pd.DataFrame, y_test, tol: float) -> Dict[str, Any]:
        model = self.bundle.model
        pred = model.predict(X_test)
        y = np.asarray(y_test)
        acc = float(np.mean(pred == y))
        reported = (self.bundle.run_summary.get("best_test_metrics") or {}).get("accuracy")
        problems = []
        if reported is not None and abs(acc - reported) > tol:
            problems.append(f"accuracy {acc:.4f} vs reported {reported:.4f}")
        cm_reported = self.bundle.test_evaluation.get("confusion_matrix")
        if cm_reported is not None:
            from sklearn.metrics import confusion_matrix

            labels = self.bundle.test_evaluation.get("classes") or list(model.classes_)
            cm = confusion_matrix(y, pred, labels=labels)
            if cm.tolist() != [[int(v) for v in r] for r in cm_reported]:
                problems.append(f"confusion matrix {cm.tolist()} vs reported {cm_reported}")
        if reported is None and cm_reported is None:
            return {"status": "skipped", "detail": "no reported test results to compare against"}
        return {"status": "mismatch" if problems else "reproduced", "detail": "; ".join(problems) or "matches",
                "accuracy": acc, "reported_accuracy": reported}

    # ------------------------------------------------------------ explain
    def explain(
        self,
        X_train: pd.DataFrame,
        X_test: Optional[pd.DataFrame] = None,
        y_test=None,
        feature_provenance: Optional[List[Dict[str, Any]]] = None,
        user_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        user_config = user_config or {}
        unknown = set(user_config) - _USER_KEYS
        if unknown:
            raise ExplainConfigError(f"Unknown user_config key(s): {sorted(unknown)}. Valid: {sorted(_USER_KEYS)}.")
        cfg = deepcopy(self.config["explain"])
        cfg.update({k: v for k, v in user_config.items() if k in cfg})
        thresholds = {**self.config["thresholds"], **user_config.get("thresholds", {})}
        self._class_labels = user_config.get("class_labels") or {}
        rs_ = int(cfg["random_state"])
        model = self.bundle.model

        Xtr = self._align(X_train, "X_train")
        Xte = self._align(X_test, "X_test") if X_test is not None else None
        if Xte is not None and y_test is not None and len(y_test) != len(Xte):
            raise FeatureMismatchError("X_test and y_test have different lengths.")

        reproduction: Dict[str, Any] = {"status": "skipped", "detail": "X_test/y_test not supplied"}
        if Xte is not None and y_test is not None:
            reproduction = self._check_reproduction(Xte, y_test, float(cfg["reproduce_tolerance"]))

        rng = np.random.RandomState(rs_)
        bg_n = min(int(cfg["background_size"]), len(Xtr))
        background = Xtr.iloc[np.sort(rng.choice(len(Xtr), bg_n, replace=False))].reset_index(drop=True)
        self._background, self._provenance = background, feature_provenance

        pool = Xte if Xte is not None else Xtr
        explained_on = "test" if Xte is not None else "train"
        n = min(int(cfg["max_explain_samples"]), len(pool))
        sample_idx = np.sort(rng.choice(len(pool), n, replace=False))
        sample = pool.iloc[sample_idx].reset_index(drop=True)

        classes = list(model.classes_)
        target_classes = [user_config["target_class"]] if user_config.get("target_class") is not None else (
            [classes[1]] if len(classes) == 2 else classes
        )
        attrs: Dict[Any, Attribution] = {
            c: compute_attribution(model, background, sample, c, cfg["method"], rs_, int(cfg["max_evals_factor"]))
            for c in target_classes
        }
        any_attr = attrs[target_classes[0]]
        names = any_attr.feature_names

        # global importance: mean |phi|, averaged over explained classes
        feat_imp = np.mean([np.abs(a.values).mean(axis=0) for a in attrs.values()], axis=0)
        agg_by_class = {c: aggregate_to_sources(a.values, names, feature_provenance) for c, a in attrs.items()}
        sources = agg_by_class[target_classes[0]][1]
        src_imp = np.mean([np.abs(agg).mean(axis=0) for agg, _ in agg_by_class.values()], axis=0)

        feature_importance = sorted(
            ({"feature": f, "importance": float(v)} for f, v in zip(names, feat_imp)),
            key=lambda d: (-d["importance"], d["feature"]),
        )
        mapping = {p["output_feature"]: p["source_column"] for p in (feature_provenance or [])}
        source_importance = []
        for si, src in enumerate(sources):
            members = [j for j, f in enumerate(names) if mapping.get(f, f) == src]
            if len(target_classes) == 1:
                lead = max(members, key=lambda j: feat_imp[j])
                d = effect_direction(sample.iloc[:, lead].values, any_attr.values[:, lead])
                d["via_feature"] = names[lead]
            else:
                d = {"kind": "multiclass", "direction": "mixed", "strength": 0.0}
            source_importance.append({
                "source": src, "importance": float(src_imp[si]), "features": [names[j] for j in members], "direction": d,
            })
        source_importance.sort(key=lambda d: (-d["importance"], d["source"]))

        # additivity diagnostic (SHAP only)
        additivity = None
        if any_attr.additive:
            additivity = float(max(
                np.max(np.abs(a.base_values + a.values.sum(axis=1) - a.outputs)) for a in attrs.values()
            ))

        local = self._local_explanations(Xte, y_test, cfg, user_config, rs_) if Xte is not None else []

        top_n = int(cfg["top_n_features"])
        explanation = {
            "method": any_attr.method, "additive": any_attr.additive, "top_n": top_n,
            "feature_importance": feature_importance, "source_importance": source_importance,
            "local": local, "reproduction": reproduction,
        }
        fs = build_facts(self.bundle, thresholds, self._class_labels, explanation)
        narrative = build_narrative(fs, self.llm)

        self.fact_sheet_ = fs
        self._cfg_used = cfg
        self.result_ = {
            "bundle": {
                "best_model": self.bundle.best_model_name, "model_sha256": self.bundle.model_sha256,
                "integrity": self.bundle.integrity,
            },
            "reproduction": reproduction,
            "method": any_attr.method, "additive": any_attr.additive, "additivity_max_error": additivity,
            "explained_on": explained_on, "n_explained": n, "background_size": bg_n,
            "global_importance": feature_importance, "source_importance": source_importance,
            "local_explanations": local, "facts": fs.to_list(),
            "narrative": narrative["text"], "narrative_mode": narrative["mode"],
            "grounding": narrative["grounding"],
            "warnings": list(self.bundle.warnings),
            "config_used": cfg,
        }
        return self.result_

    def _local_explanations(self, Xte, y_test, cfg, user_config, rs_) -> List[Dict[str, Any]]:
        model = self.bundle.model
        rows: List[int] = []
        if y_test is not None and int(cfg["n_error_examples"]) > 0:
            y = np.asarray(y_test)
            proba = model.predict_proba(Xte)
            pred = np.asarray(model.classes_)[proba.argmax(axis=1)]
            wrong = np.where(pred != y)[0]
            order = wrong[np.argsort(-proba[wrong].max(axis=1), kind="stable")]
            rows.extend(int(i) for i in order[: int(cfg["n_error_examples"])])
        for r in user_config.get("rows", []) or []:
            if not 0 <= int(r) < len(Xte):
                raise ExplainConfigError(f"rows entry {r} out of range for X_test with {len(Xte)} rows.")
            if int(r) not in rows:
                rows.append(int(r))
        return [self._explain_row(Xte.iloc[[r]], r, None if y_test is None else np.asarray(y_test)[r], cfg, rs_) for r in rows]

    def _explain_row(self, x_row: pd.DataFrame, row_id, actual, cfg, rs_) -> Dict[str, Any]:
        model = self.bundle.model
        proba = model.predict_proba(x_row)[0]
        classes = list(model.classes_)
        predicted = classes[int(np.argmax(proba))]
        target = classes[1] if len(classes) == 2 else predicted
        att = compute_attribution(model, self._background, x_row.reset_index(drop=True), target,
                                  cfg["method"], rs_, int(cfg["max_evals_factor"]))
        mapping = {p["output_feature"]: p["source_column"] for p in (self._provenance or [])}
        contribs = sorted(
            ({"feature": f, "source_column": mapping.get(f, f), "value": float(att.data.iloc[0][f]), "contribution": float(v)}
             for f, v in zip(att.feature_names, att.values[0])),
            key=lambda d: (-abs(d["contribution"]), d["feature"]),
        )
        item = {
            "row": row_id if isinstance(row_id, str) else int(row_id), "predicted": _py(predicted), "target": _py(target),
            "probability": float(att.outputs[0]), "base_value": float(att.base_values[0]),
            "actual": None if actual is None else _py(actual),
            "top_contributions": contribs[: int(cfg["top_n_features"])],
            "method": att.method,
        }
        if att.additive:
            item["additivity_error"] = float(abs(att.base_values[0] + att.values[0].sum() - att.outputs[0]))
        return item

    def explain_instance(self, x: Any) -> Dict[str, Any]:
        if self.result_ is None:
            raise NotExplainedError("Call .explain() before .explain_instance().")
        frame = x.to_frame().T if isinstance(x, pd.Series) else x
        frame = self._align(frame.reset_index(drop=True), "instance")
        out = self._explain_row(frame, "instance", None, self._cfg_used, int(self._cfg_used["random_state"]))
        lab = lambda c: self._class_labels.get(c, f"class {c}")  # noqa: E731
        out["summary"] = (
            f"The model predicts {lab(out['predicted'])}; P({lab(out['target'])}) = {out['probability']:.3f} versus a "
            f"base rate of {out['base_value']:.3f}. Largest contributions: "
            + "; ".join(f"{c['feature']}={c['value']:.3g} ({c['contribution']:+.3f})" for c in out["top_contributions"][:3]) + "."
        )
        return out

    def ask(self, question: str) -> Dict[str, Any]:
        fs = self.fact_sheet_
        if fs is None:  # answer from the bundle alone if explain() hasn't been run
            fs = build_facts(self.bundle, self.config["thresholds"], self._class_labels, None)
        return answer_question(fs, question, self.llm)

    def save(self, out_dir: Any, plots: bool = True) -> Dict[str, str]:
        if self.result_ is None:
            raise NotExplainedError("Call .explain() before .save().")
        from .report_io import save_report

        return save_report(self, Path(out_dir), plots=plots)


def _py(v: Any) -> Any:
    return v.item() if hasattr(v, "item") else v
