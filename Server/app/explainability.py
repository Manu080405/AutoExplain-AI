
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from starlette.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from explainability_module import ExplainabilityEngine
from explainability_module.bundle import load_bundle
from explainability_module.exceptions import (
    IntegrityError,
    ModelLoadError,
    FeatureMismatchError,
    ExplainConfigError,
    NotExplainedError,
)

from .auth import current_user
from .database import (
    get_gridfs_bucket,
    get_preprocessing_runs_collection,
    get_training_runs_collection,
)
from .preprocessing import get_owned_run


router = APIRouter(
    prefix="/explainability",
    tags=["Explainability"],
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# JSON SERIALIZATION
# ---------------------------------------------------------------------

def json_safe(value: Any):
    """Convert common Python, NumPy and MongoDB values into JSON-safe data."""

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, ObjectId):
        return str(value)

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


# ---------------------------------------------------------------------
# GRIDFS HELPERS
# ---------------------------------------------------------------------

async def download_gridfs_file(
    bucket,
    file_id,
    destination: Path,
):
    """Download a GridFS artifact into a local file."""

    if isinstance(file_id, str) and ObjectId.is_valid(file_id):
        file_id = ObjectId(file_id)

    stream = await bucket.open_download_stream(file_id)
    contents = await stream.read()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination.write_bytes(contents)


async def upload_explanation_artifact(
    bucket,
    source: Path,
    relative_name: str,
    owner_id: ObjectId,
    training_run_id: ObjectId,
    preprocessing_run_id: ObjectId,
    dataset_id: ObjectId,
):
    """Upload an explanation report to GridFS."""

    return await bucket.upload_from_stream(
        f"{training_run_id}_explanation_{source.name}",
        source.read_bytes(),
        metadata={
            "owner_id": str(owner_id),
            "training_run_id": str(training_run_id),
            "preprocessing_run_id": str(preprocessing_run_id),
            "dataset_id": str(dataset_id),
            "artifact_type": "explainability_artifact",
            "relative_path": relative_name,
        },
    )


# ---------------------------------------------------------------------
# TARGET ENCODING
# ---------------------------------------------------------------------

def encode_target(
    target: pd.Series,
    label_encoder_classes: list,
) -> pd.Series:
    """
    Convert original target labels from the preprocessing CSV into the
    integer labels used by the fitted AutoML classification estimator.

    The AutoML trainer uses LabelEncoder fitted on the combined original
    train and test target values.
    """

    if not label_encoder_classes:
        raise ValueError(
            "The model bundle does not contain label_encoder_classes."
        )

    # CSV parsing can convert numeric target values to NumPy/Python scalars.
    # String comparison provides a stable mapping for the saved JSON values.
    mapping = {
        str(value): index
        for index, value in enumerate(label_encoder_classes)
    }

    encoded = target.astype(str).map(mapping)

    if encoded.isna().any():
        unknown = (
            target.loc[encoded.isna()]
            .astype(str)
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            "Some target labels could not be matched to the model's "
            f"saved label encoder classes: {unknown[:10]}"
        )

    return encoded.astype(int)


# ---------------------------------------------------------------------
# TRAINING RUN LOOKUP
# ---------------------------------------------------------------------

async def get_owned_training_run(
    training_run_id: str,
    user: dict,
):
    """Fetch a training run belonging to the authenticated user."""

    if not ObjectId.is_valid(training_run_id):
        raise HTTPException(
            status_code=404,
            detail="Training run not found.",
        )

    run = await get_training_runs_collection().find_one(
        {
            "_id": ObjectId(training_run_id),
            "owner_id": ObjectId(user["id"]),
        }
    )

    if not run:
        raise HTTPException(
            status_code=404,
            detail="Training run not found.",
        )

    return run


# ---------------------------------------------------------------------
# BUNDLE RECONSTRUCTION
# ---------------------------------------------------------------------

async def reconstruct_training_bundle(
    training_run: dict,
    preprocessing_run: dict,
    temp_dir: Path,
    bucket,
):
    """
    Reconstruct the exact AutoML artifact directory from GridFS.

    Artifact keys are relative paths generated by the training pipeline.
    Unsafe paths are rejected rather than written outside the temporary
    bundle directory.
    """

    artifacts = training_run.get("artifacts") or {}

    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(
            "The training run does not contain any saved artifacts."
        )

    root = temp_dir.resolve()

    for relative_name, file_id in artifacts.items():
        if not isinstance(relative_name, str) or not file_id:
            raise ValueError(
                "The training run contains an invalid artifact reference."
            )

        relative_path = PurePosixPath(
            relative_name.replace("\\", "/")
        )

        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or ":" in relative_name
            or not relative_path.parts
        ):
            raise ValueError(
                f"Unsafe training artifact path: {relative_name!r}"
            )

        destination = (
            temp_dir / Path(*relative_path.parts)
        ).resolve()

        if root not in destination.parents:
            raise ValueError(
                f"Training artifact escapes its bundle directory: "
                f"{relative_name!r}"
            )

        await download_gridfs_file(
            bucket,
            file_id,
            destination,
        )

    return temp_dir


# ---------------------------------------------------------------------
# EXPLANATION GENERATION
# ---------------------------------------------------------------------

def generate_explanations(
    bundle_dir: Path,
    train_csv: Path,
    test_csv: Path,
    provenance_path: Path | None,
    output_dir: Path,
):
    """
    Run the explainability engine.

    This function is synchronous and is called through run_in_threadpool
    so SHAP computation does not block FastAPI's event loop.
    """

    # Load and verify the reconstructed training bundle.
    bundle = load_bundle(
        bundle_dir,
        load_model=True,
        strict_integrity=True,
    )

    metadata = bundle.model_metadata or {}

    task = str(
        metadata.get("task")
        or bundle.run_summary.get("task")
        or ""
    ).lower()

    if task != "classification":
        raise ValueError(
            "The current explainability engine supports classification "
            f"models only. This training run has task={task or 'unknown'}."
        )

    if bundle.model is None:
        raise ModelLoadError(
            "The training bundle does not contain a loaded model."
        )

    if not hasattr(bundle.model, "predict_proba"):
        raise ValueError(
            "The selected model does not implement predict_proba. "
            "The current SHAP classification explainer requires "
            "probability predictions."
        )

    classes = metadata.get("label_encoder_classes")

    if not classes:
        raise ValueError(
            "The training bundle is missing label_encoder_classes. "
            "The original target labels cannot be safely encoded."
        )

    # Load the exact processed data used by AutoML.
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    target_column = None

    # The target is stored in the preprocessing summary, but the caller
    # also supplies the preprocessing run's target column separately.
    if provenance_path is not None:
        # Provenance is loaded below. It does not determine the target.
        pass

    # Read target column from the training run's upstream preprocessing
    # summary, which is reconstructed separately by the caller.
    summary_path = bundle_dir / "_preprocessing_summary.json"

    if summary_path.is_file():
        preprocessing_summary = json.loads(
            summary_path.read_text(encoding="utf-8")
        )
        target_column = (
            preprocessing_summary.get("target_column")
            or preprocessing_summary.get("target")
        )

    if not target_column:
        raise ValueError(
            "Could not determine the target column from the "
            "preprocessing summary."
        )

    if target_column not in train_df.columns:
        raise ValueError(
            f"Target column '{target_column}' is missing from train CSV."
        )

    if target_column not in test_df.columns:
        raise ValueError(
            f"Target column '{target_column}' is missing from test CSV."
        )

    y_train = encode_target(
        train_df[target_column],
        classes,
    )

    y_test = encode_target(
        test_df[target_column],
        classes,
    )

    X_train = train_df.drop(columns=[target_column])
    X_test = test_df.drop(columns=[target_column])

    # Use the original AutoML feature order, not an arbitrary CSV order.
    feature_names = bundle.feature_names

    if not feature_names:
        raise ValueError(
            "Feature names are missing from the saved model bundle."
        )

    missing_train = [
        name for name in feature_names
        if name not in X_train.columns
    ]

    missing_test = [
        name for name in feature_names
        if name not in X_test.columns
    ]

    if missing_train or missing_test:
        raise ValueError(
            "Processed CSV features do not match the trained model. "
            f"Missing in train: {missing_train}; "
            f"missing in test: {missing_test}."
        )

    X_train = X_train.loc[:, feature_names]
    X_test = X_test.loc[:, feature_names]

    # The engine currently expects numeric, finite feature values.
    X_train = X_train.apply(pd.to_numeric, errors="raise")
    X_test = X_test.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError(
            "Training features contain non-finite values."
        )

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError(
            "Test features contain non-finite values."
        )

    # Read feature provenance in the format expected by the engine.
    feature_provenance = None

    if provenance_path is not None and provenance_path.is_file():
        provenance_data = json.loads(
            provenance_path.read_text(encoding="utf-8")
        )

        if isinstance(provenance_data, dict):
            feature_provenance = provenance_data.get(
                "feature_provenance",
                [],
            )
        elif isinstance(provenance_data, list):
            feature_provenance = provenance_data

    # Generate SHAP explanations.
    engine = ExplainabilityEngine(
        bundle_dir,
        strict_integrity=True,
    )

    engine.explain(
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        feature_provenance=feature_provenance,
    )

    # Save machine-readable and visual reports.
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    engine.save(
        output_dir,
        plots=True,
    )

    result = getattr(engine, "result_", None)

    if not isinstance(result, dict):
        raise RuntimeError(
            "The explainability engine did not produce a valid result."
        )

    # Add metadata that helps interpret the explanation correctly.
    result["target_column"] = target_column
    result["task"] = task
    result["best_model"] = bundle.best_model_name
    result["feature_count"] = len(feature_names)
    result["train_rows"] = len(X_train)
    result["test_rows"] = len(X_test)
    result["refit_on_train_and_test"] = bool(
        metadata.get("refit_on_train_and_test", False)
    )

    if result["refit_on_train_and_test"]:
        result.setdefault("warnings", []).append(
            "The saved model was refitted using training and test data. "
            "The test set is therefore not independent of the final "
            "estimator; reproduction results should be interpreted "
            "with this limitation."
        )

    return json_safe(result)


# ---------------------------------------------------------------------
# GENERATE EXPLANATIONS
# ---------------------------------------------------------------------

@router.post("/runs/{training_run_id}/generate")
async def generate_run_explanations(
    training_run_id: str,
    user: dict = Depends(current_user),
):
    """Generate SHAP explanations for an owned completed training run."""

    training_run = await get_owned_training_run(
        training_run_id,
        user,
    )

    if training_run.get("status") != "completed":
        raise HTTPException(
            status_code=409,
            detail=(
                "Explanations can only be generated after training "
                "has completed."
            ),
        )

    preprocessing_run_id = training_run.get(
        "preprocessing_run_id"
    )

    preprocessing_run = await get_owned_run(
        str(preprocessing_run_id),
        user,
    )

    if preprocessing_run.get("status") != "completed":
        raise HTTPException(
            status_code=409,
            detail="The preprocessing run has not completed.",
        )

    if (
        preprocessing_run.get("dataset_id")
        != training_run.get("dataset_id")
    ):
        raise HTTPException(
            status_code=409,
            detail="The training and preprocessing runs do not match.",
        )

    owner_id = ObjectId(user["id"])
    training_id = training_run["_id"]
    preprocessing_id = preprocessing_run["_id"]
    dataset_id = training_run["dataset_id"]

    runs = get_training_runs_collection()
    bucket = get_gridfs_bucket()

    uploaded_ids = {}

    await runs.update_one(
        {
            "_id": training_id,
            "owner_id": owner_id,
        },
        {
            "$set": {
                "explainability.status": "running",
                "explainability.started_at": datetime.now(timezone.utc),
            }
        },
    )

    try:
        with TemporaryDirectory(
            prefix="autoexplainai_explainability_"
        ) as temp:

            root = Path(temp)
            bundle_dir = root / "bundle"
            output_dir = root / "explanations"

            bundle_dir.mkdir(parents=True)
            output_dir.mkdir(parents=True)

            # Reconstruct all original AutoML artifacts.
            await reconstruct_training_bundle(
                training_run,
                preprocessing_run,
                bundle_dir,
                bucket,
            )

            # Reconstruct the processed train/test datasets.
            preprocessing_artifacts = (
                preprocessing_run.get("artifacts") or {}
            )

            train_file_id = preprocessing_artifacts.get(
                "train_file_id"
            )
            test_file_id = preprocessing_artifacts.get(
                "test_file_id"
            )

            if not train_file_id or not test_file_id:
                raise ValueError(
                    "The preprocessing run is missing train/test CSV files."
                )

            train_csv = root / "train_processed.csv"
            test_csv = root / "test_processed.csv"

            await download_gridfs_file(
                bucket,
                train_file_id,
                train_csv,
            )

            await download_gridfs_file(
                bucket,
                test_file_id,
                test_csv,
            )

            # Reconstruct upstream preprocessing reports.
            report_ids = preprocessing_artifacts.get(
                "json_reports"
            ) or {}

            provenance_path = None

            provenance_id = report_ids.get(
                "feature_provenance.json"
            )

            if provenance_id:
                provenance_path = root / "feature_provenance.json"

                await download_gridfs_file(
                    bucket,
                    provenance_id,
                    provenance_path,
                )

            summary_id = report_ids.get(
                "preprocessing_summary.json"
            )

            if not summary_id:
                raise ValueError(
                    "The preprocessing summary is missing. "
                    "The target column cannot be determined safely."
                )

            summary_path = (
                bundle_dir / "_preprocessing_summary.json"
            )

            await download_gridfs_file(
                bucket,
                summary_id,
                summary_path,
            )

            # Run CPU-intensive SHAP work outside the event loop.
            result = await run_in_threadpool(
                generate_explanations,
                bundle_dir,
                train_csv,
                test_csv,
                provenance_path,
                output_dir,
            )

            # Persist the main explanation result as JSON too.
            result_path = output_dir / "explanation_result.json"

            result_path.write_text(
                json.dumps(
                    json_safe(result),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Upload all generated report files to GridFS.
            report_paths = sorted(
                path
                for path in output_dir.rglob("*")
                if path.is_file()
            )

            if not report_paths:
                raise RuntimeError(
                    "The explainability engine produced no report files."
                )

            for path in report_paths:
                relative_name = (
                    "explainability/"
                    + path.relative_to(output_dir).as_posix()
                )

                file_id = await upload_explanation_artifact(
                    bucket,
                    path,
                    relative_name,
                    owner_id,
                    training_id,
                    preprocessing_id,
                    dataset_id,
                )

                uploaded_ids[relative_name] = file_id

        completed_at = datetime.now(timezone.utc)

        # Save result summary and report references on the training run.
        await runs.update_one(
            {
                "_id": training_id,
                "owner_id": owner_id,
            },
            {
                "$set": {
                    "explainability": {
                        "status": "completed",
                        "started_at": (
                            training_run.get("explainability") or {}
                        ).get("started_at"),
                        "completed_at": completed_at,
                        "summary": result,
                        "artifacts": uploaded_ids,
                    }
                }
            },
        )

        return {
            "training_run_id": str(training_id),
            "status": "completed",
            "explainability": result,
            "artifacts": list(uploaded_ids.keys()),
        }

    except (
        IntegrityError,
        ModelLoadError,
        FeatureMismatchError,
        ExplainConfigError,
        NotExplainedError,
        ValueError,
    ) as exc:

        logger.exception(
            "Explainability generation rejected for run %s",
            training_id,
        )

        for file_id in uploaded_ids.values():
            try:
                await bucket.delete(file_id)
            except Exception:
                logger.exception(
                    "Could not clean up explanation artifact."
                )

        await runs.update_one(
            {
                "_id": training_id,
                "owner_id": owner_id,
            },
            {
                "$set": {
                    "explainability.status": "failed",
                    "explainability.error": (
                        f"{type(exc).__name__}: {str(exc)[:1000]}"
                    ),
                    "explainability.completed_at": (
                        datetime.now(timezone.utc)
                    ),
                }
            },
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Unexpected explainability failure for run %s",
            training_id,
        )

        for file_id in uploaded_ids.values():
            try:
                await bucket.delete(file_id)
            except Exception:
                logger.exception(
                    "Could not clean up explanation artifact."
                )

        await runs.update_one(
            {
                "_id": training_id,
                "owner_id": owner_id,
            },
            {
                "$set": {
                    "explainability.status": "failed",
                    "explainability.error": (
                        f"{type(exc).__name__}: {str(exc)[:1000]}"
                    ),
                    "explainability.completed_at": (
                        datetime.now(timezone.utc)
                    ),
                }
            },
        )

        raise HTTPException(
            status_code=500,
            detail="Explainability generation failed. Check the server logs.",
        ) from exc


# ---------------------------------------------------------------------
# GET EXPLANATION RESULTS
# ---------------------------------------------------------------------

@router.get("/runs/{training_run_id}")
async def get_run_explanations(
    training_run_id: str,
    user: dict = Depends(current_user),
):
    """Retrieve explanation results for an owned training run."""

    training_run = await get_owned_training_run(
        training_run_id,
        user,
    )

    explanation = training_run.get("explainability")

    if not explanation:
        raise HTTPException(
            status_code=404,
            detail="No explanations have been generated for this run.",
        )

    return {
        "training_run_id": training_run_id,
        "status": explanation.get("status"),
        "error": explanation.get("error"),
        "started_at": json_safe(explanation.get("started_at")),
        "completed_at": json_safe(explanation.get("completed_at")),
        "explainability": json_safe(
            explanation.get("summary")
        ),
        "artifacts": list(
            (explanation.get("artifacts") or {}).keys()
        ),
    }


# ---------------------------------------------------------------------
# DOWNLOAD EXPLANATION ARTIFACT
# ---------------------------------------------------------------------

@router.get("/runs/{training_run_id}/artifacts/download")
async def download_explanation_artifact(
    training_run_id: str,
    artifact_path: str,
    user: dict = Depends(current_user),
):
    """Download one explanation report belonging to an owned run."""

    training_run = await get_owned_training_run(
        training_run_id,
        user,
    )

    explanation = training_run.get("explainability") or {}

    if explanation.get("status") != "completed":
        raise HTTPException(
            status_code=409,
            detail="Explanation reports are not available yet.",
        )

    file_id = (
        explanation.get("artifacts") or {}
    ).get(artifact_path)

    if not file_id:
        raise HTTPException(
            status_code=404,
            detail="Explanation artifact not found.",
        )

    bucket = get_gridfs_bucket()

    try:
        if isinstance(file_id, str) and ObjectId.is_valid(file_id):
            file_id = ObjectId(file_id)

        stream = await bucket.open_download_stream(file_id)
        contents = await stream.read()

    except Exception as exc:
        logger.exception(
            "Could not download explanation artifact %s",
            artifact_path,
        )

        raise HTTPException(
            status_code=404,
            detail="Explanation artifact could not be read.",
        ) from exc

    filename = Path(artifact_path).name

    return StreamingResponse(
        iter([contents]),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{filename}"'
            )
        },
    )
