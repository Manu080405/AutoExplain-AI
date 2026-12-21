"""Model-agnostic feature attribution.

The winning model from the training module may be a soft-voting ensemble (or
any other estimator), so tree-specific explainers can't be assumed. Both
backends only need `model.predict_proba`:

  * "shap"      -- shap.PermutationExplainer over an Independent masker built
                   from a *training-data* background. Values are additive
                   (local accuracy): base_value + sum(values) == model output.
  * "occlusion" -- dependency-free fallback. Each feature is replaced by draws
                   from the background and the average drop in output is the
                   attribution. NOT additive, and labelled as approximate in
                   every report.

The model is only ever called for prediction; it is never refit or mutated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .exceptions import ExplainConfigError


def shap_available() -> bool:
    try:
        import shap  # noqa: F401

        return True
    except ImportError:
        return False


@dataclass
class Attribution:
    values: np.ndarray          # (n_rows, n_features) contribution to P(target_class)
    base_values: np.ndarray     # (n_rows,) expected output over the background
    outputs: np.ndarray         # (n_rows,) model output P(target_class) for each row
    data: pd.DataFrame          # the explained rows
    feature_names: List[str]
    target_class: Any
    method: str
    additive: bool


def _proba_fn(model: Any, feature_names: Sequence[str], class_index: int):
    names = list(feature_names)

    def f(z):
        frame = pd.DataFrame(np.asarray(z), columns=names)
        return model.predict_proba(frame)[:, class_index]

    return f


def resolve_method(method: str) -> str:
    if method not in ("auto", "shap", "occlusion"):
        raise ExplainConfigError(f"method must be auto|shap|occlusion, got {method!r}.")
    if method == "auto":
        return "shap" if shap_available() else "occlusion"
    if method == "shap" and not shap_available():
        raise ExplainConfigError("method='shap' requested but the 'shap' package is not installed.")
    return method


def compute_attribution(
    model: Any,
    background: pd.DataFrame,
    X: pd.DataFrame,
    target_class: Any,
    method: str = "auto",
    random_state: int = 42,
    max_evals_factor: int = 4,
) -> Attribution:
    if not hasattr(model, "predict_proba"):
        raise ExplainConfigError("The model does not implement predict_proba(); cannot attribute probabilities.")
    classes = list(model.classes_)
    if target_class not in classes:
        raise ExplainConfigError(f"target_class {target_class!r} not in model classes {classes}.")
    class_index = classes.index(target_class)
    names = list(X.columns)
    f = _proba_fn(model, names, class_index)
    method = resolve_method(method)
    outputs = f(X.values)

    if method == "shap":
        import shap

        masker = shap.maskers.Independent(background.values, max_samples=len(background))
        explainer = shap.PermutationExplainer(f, masker, seed=random_state)
        n_feat = len(names)
        max_evals = max(2 * n_feat + 1, int(max_evals_factor) * n_feat)
        exp = explainer(X.values, max_evals=max_evals, silent=True)
        values = np.asarray(exp.values)
        base = np.asarray(exp.base_values).reshape(-1)
        additive = True
    else:
        rng = np.random.RandomState(random_state)
        bg = background.values
        base_val = float(np.mean(f(bg)))
        values = np.zeros((len(X), len(names)))
        n_draw = min(len(bg), 50)
        draw_idx = rng.choice(len(bg), size=n_draw, replace=False)
        for i, row in enumerate(X.values):
            for j in range(len(names)):
                tiled = np.tile(row, (n_draw, 1))
                tiled[:, j] = bg[draw_idx, j]
                values[i, j] = outputs[i] - float(np.mean(f(tiled)))
        base = np.full(len(X), base_val)
        additive = False

    return Attribution(
        values=values, base_values=base, outputs=np.asarray(outputs), data=X.reset_index(drop=True),
        feature_names=names, target_class=target_class, method=method, additive=additive,
    )


# ----------------------------------------------------------------- aggregation
def aggregate_to_sources(
    values: np.ndarray, feature_names: Sequence[str], provenance: Optional[List[Dict[str, Any]]]
):
    """Sum signed contributions of every derived feature (e.g. the one-hot
    levels Sex_male / Sex_female) back to its source column.

    Summation is only exact for additive attributions (SHAP): the group's
    contribution to one prediction is the sum of its members'. Global
    importance for a source is then mean(|group sum|) -- NOT the sum of the
    members' mean |value|s, which would overstate groups whose members
    cancel each other out.
    """
    mapping = {p["output_feature"]: p["source_column"] for p in (provenance or [])}
    sources: List[str] = []
    for name in feature_names:
        src = mapping.get(name, name)
        if src not in sources:
            sources.append(src)
    agg = np.zeros((values.shape[0], len(sources)))
    for j, name in enumerate(feature_names):
        agg[:, sources.index(mapping.get(name, name))] += values[:, j]
    return agg, sources


def effect_direction(feature_values: np.ndarray, shap_values: np.ndarray) -> Dict[str, Any]:
    """Describe how a feature's value relates to its contribution."""
    x = np.asarray(feature_values, dtype=float)
    s = np.asarray(shap_values, dtype=float)
    uniq = np.unique(x[~np.isnan(x)])
    if len(uniq) < 2 or np.std(s) == 0:
        return {"kind": "constant", "direction": "none", "strength": 0.0}
    if set(np.round(uniq, 6)) <= {0.0, 1.0}:
        delta = float(s[x == 1].mean() - s[x == 0].mean()) if (x == 1).any() and (x == 0).any() else 0.0
        return {
            "kind": "binary",
            "direction": "raises" if delta > 0 else "lowers",
            "strength": abs(delta),
            "delta_when_present": delta,
        }
    from scipy.stats import spearmanr

    rho = float(spearmanr(x, s).correlation)
    if np.isnan(rho) or abs(rho) < 0.1:
        return {"kind": "numeric", "direction": "mixed", "strength": 0.0, "rank_correlation": 0.0 if np.isnan(rho) else rho}
    return {
        "kind": "numeric",
        "direction": "raises" if rho > 0 else "lowers",
        "strength": abs(rho),
        "rank_correlation": rho,
    }
