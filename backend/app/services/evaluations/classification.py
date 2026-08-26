"""Classification scoring.

Split deliberately in two. Per case a classifier is simply right or wrong, so
that is all a single run can record. Precision, recall and F1 are corpus-level
quantities — they need every prediction at once — so they are computed during
aggregation from the labels each run stored.

Averaging per-case F1 would be meaningless, which is why this is not folded into
the per-run evaluator like the other metrics.
"""

import json
from dataclasses import dataclass, field

from app.core.enums import FailureCategory
from app.services.evaluations.deterministic import EvalResult
from app.services.evaluations.text import tokenize


def normalize_label(value: object) -> str:
    """Reduce a label to a comparable form.

    Models answer "CANCELLATION", "cancellation" and "Cancellation." for the
    same class; treating those as different would report a failure that is
    purely presentational.
    """
    if isinstance(value, dict):
        # Tolerate a model that wrapped its answer, e.g. {"label": "REFUND"}.
        for key in ("label", "class", "category", "answer"):
            if key in value:
                value = value[key]
                break
        else:
            value = json.dumps(value, sort_keys=True)
    return " ".join(tokenize(str(value)))


def classification_accuracy(raw_output: str, expected: object) -> EvalResult:
    """Score one case, recording both labels for later corpus aggregation."""
    predicted = normalize_label(raw_output)
    truth = normalize_label(expected)
    correct = predicted == truth

    return EvalResult(
        score=1.0 if correct else 0.0,
        # These two keys are the contract with confusion_matrix() below.
        criteria={"expected_label": truth, "predicted_label": predicted, "correct": correct},
        failures=(
            []
            if correct
            else [
                (
                    FailureCategory.WRONG_LABEL,
                    f"expected {truth!r}, predicted {predicted!r}",
                )
            ]
        ),
    )


@dataclass
class LabelScore:
    label: str
    support: int  # how many cases genuinely belong to this class
    predicted: int  # how many times the model chose it
    correct: int
    precision: float
    recall: float
    f1: float


@dataclass
class ClassificationReport:
    labels: list[LabelScore] = field(default_factory=list)
    # confusion[expected][predicted] = count
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    macro_f1: float = 0.0
    micro_f1: float = 0.0

    def as_dict(self) -> dict:
        return {
            "labels": [label.__dict__ for label in self.labels],
            "confusion": self.confusion,
            "macro_f1": self.macro_f1,
            "micro_f1": self.micro_f1,
        }


def _safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def build_report(pairs: list[tuple[str, str]]) -> ClassificationReport:
    """Per-class precision/recall/F1 and a confusion matrix.

    `pairs` is (expected, predicted). Accuracy alone says how often a
    configuration is right; this says which classes it confuses, which is
    usually the actionable part.
    """
    if not pairs:
        return ClassificationReport()

    labels = sorted({label for pair in pairs for label in pair})
    confusion = {truth: dict.fromkeys(labels, 0) for truth in labels}
    for truth, predicted in pairs:
        confusion[truth][predicted] += 1

    scores: list[LabelScore] = []
    total_correct = 0
    for label in labels:
        correct = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_count = sum(confusion[truth][label] for truth in labels)
        precision = _safe_divide(correct, predicted_count)
        recall = _safe_divide(correct, support)
        f1 = (
            _safe_divide(2 * precision * recall, precision + recall)
            if (precision + recall)
            else 0.0
        )
        total_correct += correct
        scores.append(
            LabelScore(
                label=label,
                support=support,
                predicted=predicted_count,
                correct=correct,
                precision=round(precision, 4),
                recall=round(recall, 4),
                f1=round(f1, 4),
            )
        )

    # Macro over classes that actually occur in the data: a class the model
    # invented but that never appears as truth would otherwise drag the average
    # down with a meaningless zero.
    present = [s for s in scores if s.support > 0]
    macro = _safe_divide(sum(s.f1 for s in present), len(present)) if present else 0.0
    # Micro-F1 over a single-label problem equals accuracy; reported for
    # comparability with tools that quote it.
    micro = _safe_divide(total_correct, len(pairs))

    return ClassificationReport(
        labels=scores,
        confusion=confusion,
        macro_f1=round(macro, 4),
        micro_f1=round(micro, 4),
    )
