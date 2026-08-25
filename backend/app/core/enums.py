from enum import StrEnum


class TaskType(StrEnum):
    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"
    GENERATION = "generation"
    QUESTION_ANSWERING = "question_answering"


class ExperimentStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RunStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    INVALID_OUTPUT = "invalid_output"


class ProviderName(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    MOCK = "mock"


class EvaluatorType(StrEnum):
    DETERMINISTIC = "deterministic"
    LLM_JUDGE = "llm_judge"


class OutputFormat(StrEnum):
    TEXT = "text"
    JSON = "json"


class FailureCategory(StrEnum):
    MISSING_FIELD = "missing_field"
    WRONG_VALUE = "wrong_value"
    INVALID_JSON = "invalid_json"
    WRONG_LABEL = "wrong_label"
    LOW_JUDGE_SCORE = "low_judge_score"
    API_ERROR = "api_error"
