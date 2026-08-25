class LabError(Exception):
    """Base error for the experiment lab."""


class ProviderError(LabError):
    """Raised when an LLM provider call fails in a non-retryable way."""


class RateLimitError(ProviderError):
    """Raised when a provider rejects a call due to rate limiting."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider call exceeds the configured timeout."""


class ConfigurationLockedError(LabError):
    """Raised when mutating a configuration whose experiment has already run."""


class DatasetValidationError(LabError):
    """Raised when a dataset fails validation for the requested task type."""
