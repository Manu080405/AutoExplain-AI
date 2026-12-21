"""
Explainability Module
======================

Module 4 of the pipeline (Analyzer -> Preprocessing -> Model Training ->
**Explainability** -> ...). Consumes the artifact bundle written by the model
training module and the fitted model inside it.

    eng = ExplainabilityEngine("training_output/", llm=None)
    result = eng.explain(X_train, X_test, y_test, feature_provenance=prep["feature_provenance"])
    eng.ask("Why was this model chosen?")
    eng.save("explanation/")
"""

from .engine import ExplainabilityEngine
from .exceptions import (
    ExplainConfigError,
    FeatureMismatchError,
    IntegrityError,
    ModelLoadError,
    NotExplainedError,
)
from .grounding import verify_grounding

__all__ = [
    "ExplainabilityEngine", "ExplainConfigError", "FeatureMismatchError", "IntegrityError",
    "ModelLoadError", "NotExplainedError", "verify_grounding",
]
__version__ = "1.0.0"
