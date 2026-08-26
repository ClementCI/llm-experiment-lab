from app.core.enums import FailureCategory
from app.services.evaluations.deterministic import (
    exact_match,
    field_accuracy,
    parse_json_output,
    schema_validity,
)


class TestParseJsonOutput:
    def test_parses_bare_json(self):
        assert parse_json_output('{"a": 1}') == {"a": 1}

    def test_parses_fenced_json(self):
        assert parse_json_output('```json\n{"a": 1}\n```') == {"a": 1}

    def test_parses_json_surrounded_by_prose(self):
        raw = 'Here is the result:\n{"a": 1}\nHope that helps!'
        assert parse_json_output(raw) == {"a": 1}

    def test_returns_none_for_unparseable(self):
        assert parse_json_output("not json at all") is None

    def test_returns_none_for_empty(self):
        assert parse_json_output("") is None


class TestExactMatch:
    def test_matches_ignoring_case_and_whitespace(self):
        assert exact_match("  CANCELLATION  ", "cancellation").score == 1.0

    def test_reports_mismatch_as_wrong_label(self):
        result = exact_match("BILLING", "CANCELLATION")
        assert result.score == 0.0
        assert result.failures[0][0] is FailureCategory.WRONG_LABEL


class TestFieldAccuracy:
    def test_all_fields_correct_scores_one(self):
        expected = {"invoice_number": "INV-123", "total": 1250.50, "currency": "EUR"}
        result = field_accuracy(
            '{"invoice_number": "INV-123", "total": 1250.50, "currency": "EUR"}', expected
        )
        assert result.score == 1.0
        assert result.failures == []

    def test_partial_credit_is_proportional(self):
        expected = {"a": 1, "b": 2, "c": 3, "d": 4}
        result = field_accuracy('{"a": 1, "b": 2, "c": 99, "d": 4}', expected)
        assert result.score == 0.75

    def test_missing_field_is_categorized(self):
        result = field_accuracy('{"a": 1}', {"a": 1, "b": 2})
        assert result.score == 0.5
        assert result.failures[0][0] is FailureCategory.MISSING_FIELD

    def test_wrong_value_is_categorized(self):
        result = field_accuracy('{"a": 99}', {"a": 1})
        assert result.failures[0][0] is FailureCategory.WRONG_VALUE

    def test_invalid_json_scores_zero_and_is_categorized(self):
        result = field_accuracy("the invoice number is INV-123", {"a": 1})
        assert result.score == 0.0
        assert result.failures[0][0] is FailureCategory.INVALID_JSON

    def test_numeric_string_does_not_match_number(self):
        # Extraction quality depends on type fidelity, not just the digits.
        assert field_accuracy('{"total": "1250.50"}', {"total": 1250.50}).score == 0.0

    def test_float_int_equivalence_is_tolerated(self):
        assert field_accuracy('{"total": 1250}', {"total": 1250.0}).score == 1.0


class TestSchemaValidity:
    SCHEMA = {
        "type": "object",
        "properties": {"total": {"type": "number"}},
        "required": ["total"],
    }

    def test_valid_document_passes(self):
        assert schema_validity('{"total": 12.5}', self.SCHEMA).score == 1.0

    def test_schema_violation_fails(self):
        result = schema_validity('{"total": "twelve"}', self.SCHEMA)
        assert result.score == 0.0
        assert result.failures[0][0] is FailureCategory.SCHEMA_VIOLATION

    def test_no_schema_only_checks_parseability(self):
        assert schema_validity('{"anything": true}', None).score == 1.0
