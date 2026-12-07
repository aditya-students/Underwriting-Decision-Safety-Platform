"""Domain-specific exception hierarchy for the underwriting safety platform."""


class UnderwritingError(Exception):
    """Base exception for all underwriting platform errors."""


class ConfigurationError(UnderwritingError):
    """Raised when configuration files are missing, malformed, or invalid."""


class DataValidationError(UnderwritingError):
    """Raised when dataset schema, types, or value constraints fail validation."""


class ModelNotLoadedError(UnderwritingError):
    """Raised when inference or evaluation is attempted without a loaded model."""


class CalibrationError(UnderwritingError):
    """Raised when probability calibration fails or receives invalid inputs."""


class DecisionPolicyError(UnderwritingError):
    """Raised when abstention or cost-policy thresholds are invalid."""
