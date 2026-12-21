
"""Loads the artifact bundle written by the model-training module.

Expected layout (all paths relative to the bundle directory):

    manifest.json            best_model, environment, files -> sha256
    run_summary.json         task, metrics, config, warnings, ...
    selection_report.json    why each algorithm was / wasn't shortlisted
    training_results.json    leaderboard, baseline, tuning, eliminated
    test_evaluation.json     confusion matrix + classification report (held-out test)
    leaderboard.csv          one row per finalist
    best_model.joblib        the fitted winner
    models/*.joblib          every finalist

Security: .joblib files are pickles, and unpickling executes code. The model
is therefore only deserialised AFTER every file listed in the manifest has
been hash-verified (or the caller explicitly passes allow_unverified_model).
Manifest keys are untrusted too: absolute paths, drive letters and ".."
segments are rejected so a crafted manifest can't point outside the bundle.
Windows-style backslash keys ("models\\\\svc.joblib") are normalised.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

import pandas as pd

from .exceptions import IntegrityError, ModelLoadError

REQUIRED_JSON = ("manifest.json", "run_summary.json")
OPTIONAL_JSON = (
    "selection_report.json",
    "test_evaluation.json",
    "training_results.json",
)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()

    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)

    return h.hexdigest()


_TEXT_SUFFIXES = {".json", ".csv", ".txt"}


def _hash_matches(path: Path, expected: str):
    """Returns (matches, line_ending_normalised)."""

    expected = str(expected).lower()
    raw = path.read_bytes()

    if hashlib.sha256(raw).hexdigest() == expected:
        return True, False

    if path.suffix.lower() in _TEXT_SUFFIXES:
        lf = raw.replace(b"\r\n", b"\n")

        for variant in (lf, lf.replace(b"\n", b"\r\n")):
            if hashlib.sha256(variant).hexdigest() == expected:
                return True, True

    return False, False


def _safe_relative(key: str) -> PurePosixPath:
    p = PurePosixPath(key.replace("\\", "/"))

    if (
        not key
        or p.is_absolute()
        or ".." in p.parts
        or any(":" in part for part in p.parts)
        or str(p) in (".", "")
    ):
        raise IntegrityError(f"Unsafe path in manifest: {key!r}")

    return p


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    except json.JSONDecodeError as exc:
        raise IntegrityError(
            f"{path.name} is not valid JSON: {exc}"
        ) from exc


@dataclass
class TrainingBundle:
    path: Path
    manifest: Dict[str, Any]
    run_summary: Dict[str, Any]
    selection_report: Dict[str, Any]
    test_evaluation: Dict[str, Any]
    training_results: Dict[str, Any]
    leaderboard: pd.DataFrame

    # Loaded estimator
    model: Any = None

    # Original AutoML bundle metadata
    model_metadata: Dict[str, Any] = field(default_factory=dict)

    model_sha256: Optional[str] = None
    integrity: Dict[str, List[str]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def best_model_name(self) -> str:
        return (
            self.run_summary.get("best_model")
            or self.manifest.get("best_model")
        )

    @property
    def feature_names(self) -> Optional[List[str]]:
        """Get feature names from the estimator or saved AutoML metadata."""

        # Prefer names attached directly to the fitted estimator.
        names = getattr(self.model, "feature_names_in_", None)

        if names is not None:
            return list(names)

        # AutoML stores the original feature order in best_model.joblib.
        names = self.model_metadata.get("features")

        if names is not None:
            return list(names)

        return None

    @property
    def classes(self) -> Optional[List[Any]]:
        cls = getattr(self.model, "classes_", None)

        if cls is not None:
            return [
                c.item() if hasattr(c, "item") else c
                for c in cls
            ]

        classes = self.test_evaluation.get("classes")

        return list(classes) if classes else None

    def best_leaderboard_row(self) -> Dict[str, Any]:
        if self.leaderboard.empty or "algorithm" not in self.leaderboard:
            return {}

        rows = self.leaderboard[
            self.leaderboard["algorithm"] == self.best_model_name
        ]

        if rows.empty:
            return {}

        row = rows.iloc[0].to_dict()

        return {
            k: (None if pd.isna(v) else v)
            for k, v in row.items()
        }


def verify_manifest(
    root: Path,
    manifest: Dict[str, Any],
) -> Dict[str, List[str]]:
    files = manifest.get("files")

    if not isinstance(files, dict) or not files:
        raise IntegrityError(
            "manifest.json has no 'files' section to verify against."
        )

    root_resolved = root.resolve()

    verified = []
    missing = []
    mismatched = []
    normalised = []

    for key, expected in sorted(files.items()):
        rel = _safe_relative(key)

        target = (
            root / Path(*rel.parts)
        ).resolve()

        if root_resolved not in target.parents:
            raise IntegrityError(
                f"Manifest path escapes the bundle directory: {key!r}"
            )

        if not target.is_file():
            missing.append(str(rel))

        else:
            ok, eol = _hash_matches(target, expected)

            if not ok:
                mismatched.append(str(rel))

            else:
                verified.append(str(rel))

                if eol:
                    normalised.append(str(rel))

    return {
        "verified": verified,
        "missing": missing,
        "mismatched": mismatched,
        "line_ending_normalised": normalised,
    }


def load_bundle(
    path: Any,
    *,
    load_model: bool = True,
    strict_integrity: bool = True,
    allow_unverified_model: bool = False,
) -> TrainingBundle:

    root = Path(path)

    if not root.is_dir():
        raise IntegrityError(
            f"Bundle directory not found: {root}"
        )

    for name in REQUIRED_JSON:
        if not (root / name).is_file():
            raise IntegrityError(
                f"Required file missing from bundle: {name}"
            )

    manifest = _read_json(root / "manifest.json")
    run_summary = _read_json(root / "run_summary.json")

    warnings: List[str] = []

    # Verify all manifest-listed files before loading the model.
    integrity = verify_manifest(root, manifest)

    if integrity["line_ending_normalised"]:
        warnings.append(
            "Verified after line-ending normalisation (CRLF/LF) for: "
            f"{integrity['line_ending_normalised']}. "
            "Content is identical; only newlines differ."
        )

    if integrity["mismatched"]:
        raise IntegrityError(
            "Hash mismatch (file changed since training): "
            f"{integrity['mismatched']}"
        )

    if integrity["missing"]:
        msg = (
            "Files listed in the manifest are missing: "
            f"{integrity['missing']}"
        )

        if strict_integrity:
            raise IntegrityError(msg)

        warnings.append(msg)

    # Validate that manifest and run summary refer to the same winner.
    if (
        manifest.get("best_model")
        and run_summary.get("best_model")
        and manifest["best_model"] != run_summary["best_model"]
    ):
        raise IntegrityError(
            f"manifest best_model {manifest['best_model']!r} "
            f"!= run_summary best_model "
            f"{run_summary['best_model']!r}; "
            "the bundle is inconsistent."
        )

    # Read optional reports.
    optional: Dict[str, Dict[str, Any]] = {}

    for name in OPTIONAL_JSON:
        if (root / name).is_file():
            optional[name] = _read_json(root / name)

        else:
            optional[name] = {}
            warnings.append(
                f"{name} not found; related facts will be omitted."
            )

    # Read leaderboard.
    leaderboard_path = root / "leaderboard.csv"

    leaderboard = (
        pd.read_csv(leaderboard_path)
        if leaderboard_path.is_file()
        else pd.DataFrame()
    )

    model = None
    model_metadata: Dict[str, Any] = {}
    model_hash = None

    if load_model:
        model_path = root / "best_model.joblib"

        if not model_path.is_file():
            raise ModelLoadError(
                "best_model.joblib not found in bundle."
            )

        # Never unpickle an unverified model unless explicitly allowed.
        if (
            "best_model.joblib" not in integrity["verified"]
            and not allow_unverified_model
        ):
            raise IntegrityError(
                "best_model.joblib is not hash-verified by the manifest; "
                "refusing to unpickle it. Pass "
                "allow_unverified_model=True only for files you trust."
            )

        # Check scikit-learn version compatibility.
        env = manifest.get("environment") or {}

        try:
            import sklearn

            trained = str(env.get("sklearn", ""))

            if (
                trained
                and trained.split(".")[:2]
                != sklearn.__version__.split(".")[:2]
            ):
                warnings.append(
                    f"Model trained with scikit-learn {trained} "
                    f"but {sklearn.__version__} is installed; "
                    "unpickling across versions can fail or behave differently."
                )

        except ImportError:
            pass

        # Load the AutoML artifact.
        try:
            import joblib

            loaded = joblib.load(model_path)

            # AutoExplainAI AutoML stores the estimator and metadata
            # together in a dictionary.
            if isinstance(loaded, dict) and "model" in loaded:
                model = loaded["model"]

                if not hasattr(model, "predict"):
                    raise ModelLoadError(
                        "The model bundle does not contain a valid estimator."
                    )

                # Preserve training metadata, including:
                # features, task, algorithm, label_encoder_classes,
                # metrics, params, and refit_on_train_and_test.
                model_metadata = loaded

            else:
                # Backward compatibility with standalone estimators.
                model = loaded
                model_metadata = {}

                if not hasattr(model, "predict"):
                    raise ModelLoadError(
                        "best_model.joblib does not contain a valid estimator."
                    )

        except ModelLoadError:
            raise

        except Exception as exc:
            raise ModelLoadError(
                f"Could not load best_model.joblib: {exc}"
            ) from exc

        model_hash = sha256_file(model_path)

    return TrainingBundle(
        path=root,
        manifest=manifest,
        run_summary=run_summary,
        selection_report=optional["selection_report.json"],
        test_evaluation=optional["test_evaluation.json"],
        training_results=optional["training_results.json"],
        leaderboard=leaderboard,
        model=model,
        model_metadata=model_metadata,
        model_sha256=model_hash,
        integrity=integrity,
        warnings=warnings,
    )
