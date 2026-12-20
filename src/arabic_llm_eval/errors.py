"""Typed errors for the platform. Every subsystem raises these, never bare strings."""


class EvalError(Exception):
    """Base class for all platform errors."""


class ValidationError(EvalError):
    """Input data, config or a record failed validation."""


class DatasetError(EvalError):
    """A dataset could not be loaded, parsed or written."""


class ProviderError(EvalError):
    """A model provider failed to produce a prediction."""


class MetricError(EvalError):
    """A metric was called with incompatible inputs."""


class StorageError(EvalError):
    """Persistence (JSON / SQLite) failed."""


class ConfigError(EvalError):
    """Configuration is missing, malformed or out of range."""


class NotFoundError(EvalError):
    """A requested run, suite or record does not exist."""
