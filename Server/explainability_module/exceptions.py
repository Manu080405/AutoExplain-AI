class ExplainabilityModuleError(Exception):
    """Base class for every error raised by the explainability module."""


class IntegrityError(ExplainabilityModuleError):
    """The training bundle failed manifest verification (missing file, hash
    mismatch, unsafe path, or manifest/run_summary disagreement). The model
    is never unpickled when this is raised."""


class ModelLoadError(ExplainabilityModuleError):
    """best_model.joblib could not be deserialised (e.g. library-version skew)."""


class FeatureMismatchError(ExplainabilityModuleError):
    """The data passed for explanation does not match the features the model was trained on."""


class ExplainConfigError(ExplainabilityModuleError):
    """Invalid user_config key/value."""


class NotExplainedError(ExplainabilityModuleError):
    """A method needing a completed .explain() run was called before it."""
