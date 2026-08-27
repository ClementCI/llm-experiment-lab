"""Evaluators for classification, generation and question answering.

These three task types previously fell through to exact_match, which scores a
correct paraphrase as zero. The tests below pin what each now measures — and,
just as importantly, what it cannot.
"""

import pytest

from app.core.enums import FailureCategory, TaskType
from app.services.evaluations.classification import (
    build_report,
    classification_accuracy,
    normalize_label,
)
from app.services.evaluations.generation import generation_similarity
from app.services.evaluations.judge import criteria_for
from app.services.evaluations.qa import citation_score, groundedness, qa_correctness
from app.services.experiments.runner import deterministic_evaluator_for


class TestEvaluatorDispatch:
    @pytest.mark.parametrize(
        ("task_type", "expected"),
        [
            (TaskType.EXTRACTION, "field_accuracy"),
            (TaskType.CLASSIFICATION, "classification_accuracy"),
            (TaskType.GENERATION, "generation_similarity"),
            (TaskType.QUESTION_ANSWERING, "qa_correctness"),
        ],
    )
    def test_each_task_type_gets_its_own_evaluator(self, task_type, expected):
        assert deterministic_evaluator_for(task_type)[0] == expected

    def test_no_task_type_falls_back_to_exact_match(self):
        # Every task type must be handled explicitly; a missing entry would
        # raise rather than silently score with the wrong metric.
        for task_type in TaskType:
            assert deterministic_evaluator_for(task_type)


class TestClassificationScoring:
    def test_label_comparison_ignores_case_and_punctuation(self):
        assert normalize_label("CANCELLATION.") == normalize_label("cancellation")

    def test_unwraps_a_json_wrapped_label(self):
        # Models often answer {"label": "REFUND"} rather than a bare string.
        assert normalize_label({"label": "REFUND"}) == "refund"

    def test_correct_label_scores_one_and_records_both(self):
        result = classification_accuracy("CANCELLATION", "cancellation")
        assert result.score == 1.0
        assert result.criteria["expected_label"] == "cancellation"
        assert result.criteria["predicted_label"] == "cancellation"
        assert result.failures == []

    def test_wrong_label_is_recorded_for_aggregation(self):
        result = classification_accuracy("BILLING", "CANCELLATION")
        assert result.score == 0.0
        assert result.criteria["expected_label"] == "cancellation"
        assert result.criteria["predicted_label"] == "billing"
        assert result.failures[0][0] is FailureCategory.WRONG_LABEL


class TestClassificationReport:
    def test_perfect_classifier(self):
        report = build_report([("a", "a"), ("b", "b"), ("a", "a")])
        assert report.macro_f1 == 1.0
        assert report.micro_f1 == 1.0

    def test_confusion_matrix_shows_which_classes_are_confused(self):
        # Every "spam" is misread as "ham" — the actionable detail that a single
        # accuracy number hides completely.
        report = build_report([("ham", "ham"), ("ham", "ham"), ("spam", "ham"), ("spam", "ham")])
        assert report.confusion["spam"]["ham"] == 2
        assert report.confusion["spam"]["spam"] == 0
        assert report.micro_f1 == 0.5

    def test_precision_and_recall_differ_for_an_over_predicted_class(self):
        report = build_report([("ham", "ham"), ("ham", "ham"), ("spam", "ham"), ("spam", "spam")])
        ham = next(label for label in report.labels if label.label == "ham")
        # Caught every ham, but two of the three "ham" calls were wrong.
        assert ham.recall == 1.0
        assert ham.precision == pytest.approx(2 / 3, abs=1e-4)

    def test_macro_f1_ignores_classes_that_never_occur(self):
        # The model invented "urgent"; it has no support, and averaging in its
        # zero would misrepresent performance on the real classes.
        report = build_report([("ham", "ham"), ("spam", "urgent")])
        urgent = next(label for label in report.labels if label.label == "urgent")
        assert urgent.support == 0
        assert report.macro_f1 == pytest.approx(0.5, abs=1e-4)

    def test_empty_input_is_an_empty_report(self):
        assert build_report([]).labels == []


class TestGenerationScoring:
    REFERENCE = "The battery lasts twelve hours on a single charge."

    def test_identical_text_scores_one(self):
        assert generation_similarity(self.REFERENCE, self.REFERENCE).score == 1.0

    def test_reports_every_metric_not_just_the_headline(self):
        criteria = generation_similarity("The battery lasts twelve hours.", self.REFERENCE).criteria
        for key in ("rouge_1", "rouge_2", "rouge_l", "bleu", "token_f1"):
            assert key in criteria

    def test_close_paraphrase_scores_higher_than_unrelated_text(self):
        close = generation_similarity("The battery lasts twelve hours.", self.REFERENCE).score
        far = generation_similarity("Shipping is free on orders over fifty euros.", self.REFERENCE)
        assert close > far.score

    def test_empty_output_is_flagged(self):
        result = generation_similarity("", self.REFERENCE)
        assert result.score == 0.0
        assert result.failures[0][0] is FailureCategory.WRONG_VALUE

    def test_low_overlap_failure_says_it_may_be_a_paraphrase(self):
        # The honest caveat: this metric cannot tell a wrong answer from a
        # correctly-worded different one.
        result = generation_similarity("Runs all day without recharging.", self.REFERENCE)
        assert result.failures
        assert "paraphrase" in result.failures[0][1]

    def test_reads_the_answer_out_of_a_structured_reference(self):
        result = generation_similarity("hello there", {"answer": "hello there"})
        assert result.score == 1.0


class TestGroundedness:
    CONTEXT = "The Eiffel Tower was completed in 1889 and stands 330 metres tall."

    def test_answer_drawn_from_context_scores_high(self):
        assert groundedness("It was completed in 1889.", self.CONTEXT) > 0.9

    def test_fabricated_answer_scores_low(self):
        assert groundedness("It was built by Roman engineers in 1650.", self.CONTEXT) < 0.5

    def test_stopwords_do_not_create_false_support(self):
        # Without stopword filtering this would look grounded purely on "the".
        assert groundedness("The the the of on in", self.CONTEXT) == 0.0

    def test_empty_answer_is_ungrounded(self):
        assert groundedness("", self.CONTEXT) == 0.0


class TestCitations:
    def test_exact_citations_score_one(self):
        score, missing, spurious = citation_score("As shown in [1] and [2].", ["1", "2"])
        assert score == 1.0
        assert missing == [] and spurious == []

    def test_missing_citation_is_reported(self):
        score, missing, _ = citation_score("As shown in [1].", ["1", "2"])
        assert score < 1.0
        assert missing == ["2"]

    def test_invented_citation_is_reported(self):
        score, _, spurious = citation_score("See [1], [7].", ["1"])
        assert score < 1.0
        assert spurious == ["7"]

    def test_citing_nothing_when_nothing_is_expected_is_correct(self):
        assert citation_score("A plain answer.", [])[0] == 1.0

    def test_citing_when_nothing_is_expected_is_wrong(self):
        assert citation_score("A plain answer [3].", [])[0] == 0.0


class TestPlainTextReferences:
    """Everything except extraction is plain text, references included.

    Expected citations are read from the reference's own [n] markers, by the
    same rule used on the model's answer.
    """

    CONTEXT = "Standard delivery takes 3-5 working days."
    ITEM_INPUT = f"Context:\n[1] {CONTEXT}\nQuestion: How long is standard delivery?"

    def test_matching_citations_score_one(self):
        result = qa_correctness(
            "Standard delivery takes 3 to 5 working days. [1]",
            "Standard delivery takes 3 to 5 working days. [1]",
            self.ITEM_INPUT,
        )
        assert result.criteria["citation_f1"] == 1.0
        assert not any(f[0] is FailureCategory.WRONG_CITATION for f in result.failures)

    def test_uncited_answer_is_flagged(self):
        result = qa_correctness(
            "Standard delivery takes 3 to 5 working days.",
            "Standard delivery takes 3 to 5 working days. [1]",
            self.ITEM_INPUT,
        )
        assert result.criteria["citations_missing"] == ["1"]

    def test_citing_a_reference_that_cites_nothing_is_wrong(self):
        # The unanswerable case: the reference cites nothing, so any citation
        # is fabricated support.
        result = qa_correctness(
            "The context does not say. [1]",
            "The context does not say.",
            self.ITEM_INPUT,
        )
        assert result.criteria["citation_f1"] == 0.0
        assert result.criteria["citations_unexpected"] == ["1"]

    def test_plain_reference_still_scores_answer_overlap(self):
        result = qa_correctness(
            "Standard delivery takes 3 to 5 working days. [1]",
            "Standard delivery takes 3 to 5 working days. [1]",
            self.ITEM_INPUT,
        )
        assert result.score == 1.0


class TestQaCorrectness:
    CONTEXT = "The Eiffel Tower was completed in 1889 and stands 330 metres tall."
    ITEM_INPUT = f"Context: {CONTEXT}\nQuestion: When was it completed?"

    def test_correct_grounded_answer_passes_cleanly(self):
        result = qa_correctness("It was completed in 1889.", "Completed in 1889.", self.ITEM_INPUT)
        assert result.score > 0.5
        assert result.criteria["groundedness"] > 0.9
        assert result.failures == []

    def test_ungrounded_answer_is_flagged_as_hallucination(self):
        result = qa_correctness(
            "It was built by Roman engineers in 1650.", "Completed in 1889.", self.ITEM_INPUT
        )
        assert any(f[0] is FailureCategory.HALLUCINATION for f in result.failures)

    def test_context_can_come_from_metadata(self):
        result = qa_correctness(
            "Completed in 1889.",
            "Completed in 1889.",
            "When was it completed?",
            {"context": self.CONTEXT},
        )
        assert result.criteria["groundedness"] > 0.9

    def test_groundedness_is_skipped_when_no_context_is_available(self):
        result = qa_correctness("Completed in 1889.", "Completed in 1889.", "When?")
        assert "groundedness" not in result.criteria

    def test_citation_mismatch_is_flagged(self):
        result = qa_correctness(
            "Completed in 1889 [1].",
            {"answer": "Completed in 1889.", "citations": ["1", "2"]},
            self.ITEM_INPUT,
        )
        assert any(f[0] is FailureCategory.WRONG_CITATION for f in result.failures)
        assert result.criteria["citations_missing"] == ["2"]

    def test_empty_answer_is_flagged(self):
        result = qa_correctness("", "Completed in 1889.", self.ITEM_INPUT)
        assert any("empty" in f[1] for f in result.failures)


class TestJudgeCriteria:
    def test_qa_judge_is_asked_about_groundedness(self):
        assert "groundedness" in criteria_for("question_answering")

    def test_generation_judge_is_asked_about_clarity(self):
        assert "clarity" in criteria_for("generation")

    def test_classification_judge_is_not_asked_about_style(self):
        # A label is right or wrong; asking about clarity wastes the call.
        assert criteria_for("classification") == ("correctness",)

    def test_unknown_task_falls_back_to_defaults(self):
        assert criteria_for(None)
