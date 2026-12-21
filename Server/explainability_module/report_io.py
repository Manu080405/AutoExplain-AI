"""Writes the explanation artifacts next to (not inside) the training bundle.

The training bundle is treated as immutable and hash-pinned, so explanations
go to their own directory with their own manifest, which records the SHA-256
of the exact model file and training manifest they describe.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .bundle import sha256_file


def _plots(result: Dict[str, Any], out: Path) -> Dict[str, str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return {}
    written = {}
    top = result["source_importance"][:10][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(top) + 1.2))
    ax.barh([t["source"] for t in top], [t["importance"] for t in top], color="#1d5f9e")
    ax.set_xlabel("Mean absolute contribution to predicted probability")
    ax.set_title("Global importance by input column")
    fig.tight_layout()
    p = out / "global_importance.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    written[p.name] = str(p)
    for i, loc in enumerate(result["local_explanations"]):
        c = loc["top_contributions"][:8][::-1]
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(c) + 1.4))
        ax.barh([f"{x['feature']}={x['value']:g}" for x in c], [x["contribution"] for x in c],
                color=["#cf4b3a" if x["contribution"] < 0 else "#2e8b57" for x in c])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"Row {loc['row']}: P(class {loc['target']}) = {loc['probability']:.2f}")
        fig.tight_layout()
        p = out / f"local_row_{loc['row']}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        written[p.name] = str(p)
    return written


def save_report(engine, out: Path, plots: bool = True) -> Dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    r = engine.result_
    paths: Dict[str, str] = {}

    def write(name: str, text: str) -> None:
        (out / name).write_text(text, encoding="utf-8")
        paths[name] = str(out / name)

    write("narrative.md", r["narrative"] + "\n")
    write("facts.json", json.dumps(r["facts"], indent=2, default=str))
    write("local_explanations.json", json.dumps(r["local_explanations"], indent=2, default=str))
    pd.DataFrame(r["global_importance"]).to_csv(out / "global_importance.csv", index=False)
    paths["global_importance.csv"] = str(out / "global_importance.csv")
    pd.DataFrame(
        [{"source": s["source"], "importance": s["importance"], "features": ";".join(s["features"]),
          "direction": s["direction"].get("direction")} for s in r["source_importance"]]
    ).to_csv(out / "source_importance.csv", index=False)
    paths["source_importance.csv"] = str(out / "source_importance.csv")
    if plots:
        paths.update(_plots(r, out))

    try:
        import shap

        shap_v = shap.__version__
    except ImportError:
        shap_v = None
    import sklearn

    files = {Path(p).name: sha256_file(Path(p)) for p in paths.values() if Path(p).is_file()}
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "describes": {
            "best_model": r["bundle"]["best_model"],
            "model_sha256": r["bundle"]["model_sha256"],
            "training_manifest_sha256": sha256_file(engine.bundle.path / "manifest.json"),
        },
        "method": r["method"], "additive": r["additive"], "explained_on": r["explained_on"],
        "reproduction": r["reproduction"], "narrative_mode": r["narrative_mode"],
        "environment": {"sklearn": sklearn.__version__, "shap": shap_v},
        "files": files,
    }
    write("explanation_manifest.json", json.dumps(manifest, indent=2, default=str))
    return paths
