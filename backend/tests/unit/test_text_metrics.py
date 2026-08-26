"""Lexical overlap metrics.

Implemented in-repo rather than pulled from a library, so their properties are
pinned here: known-value cases where the answer can be computed by hand, and the
boundary conditions that silently produce nonsense if unhandled.
"""

import pytest

from app.services.evaluations.text import (
    bleu,
    normalized_exact_match,
    rouge_l,
    rouge_n,
    token_f1,
    tokenize,
)


class TestTokenize:
    def test_casefolds_and_splits_on_punctuation(self):
        assert tokenize("Hello, World!") == ["hello", "world"]

    def test_keeps_accented_characters_whole(self):
        # A byte- or ascii-oriented split would shatter this into fragments and
        # quietly wreck every metric on non-English text.
        assert tokenize("société générale") == ["société", "générale"]

    def test_keeps_digits(self):
        assert tokenize("invoice 42") == ["invoice", "42"]

    def test_empty_string_is_no_tokens(self):
        assert tokenize("") == []


class TestRougeN:
    def test_identical_text_scores_one(self):
        assert rouge_n("the cat sat", "the cat sat", 1) == 1.0

    def test_recall_oriented_not_precision(self):
        # Every reference unigram is present, so recall is perfect even though
        # the candidate padded heavily. That is ROUGE's definition.
        assert rouge_n("the cat sat on the mat today", "the cat sat", 1) == 1.0

    def test_half_the_reference_covered(self):
        # reference unigrams: a b c d ; candidate covers a b
        assert rouge_n("a b", "a b c d", 1) == 0.5

    def test_bigrams_are_stricter_than_unigrams(self):
        candidate, reference = "the cat sat", "the cat quickly sat"
        assert rouge_n(candidate, reference, 2) < rouge_n(candidate, reference, 1)

    def test_repeated_candidate_ngram_cannot_double_count(self):
        # "a" appears once in the reference; repeating it must not inflate recall.
        assert rouge_n("a a a a", "a b", 1) == 0.5

    def test_no_overlap_scores_zero(self):
        assert rouge_n("xyz", "abc", 1) == 0.0

    def test_empty_reference_and_candidate_scores_one(self):
        assert rouge_n("", "", 1) == 1.0

    def test_text_shorter_than_n_falls_back_to_token_equality(self):
        # Neither side has 5-grams, so the ratio is undefined. Identical text
        # must still score 1.0...
        assert rouge_n("a b", "a b", 5) == 1.0

    def test_short_disjoint_text_does_not_score_perfect(self):
        # ...but unrelated text must not, which it did when "no n-grams on
        # either side" was treated as a match.
        assert rouge_n("a b", "c d", 5) == 0.0


class TestRougeL:
    def test_identical_text_scores_one(self):
        assert rouge_l("the cat sat", "the cat sat") == 1.0

    def test_tolerates_insertions_unlike_bigrams(self):
        # LCS still finds "the cat sat" in order despite the inserted word.
        assert rouge_l("the cat quickly sat", "the cat sat") > 0.7

    def test_penalises_reordering(self):
        in_order = rouge_l("a b c", "a b c")
        shuffled = rouge_l("c b a", "a b c")
        assert shuffled < in_order

    def test_disjoint_text_scores_zero(self):
        assert rouge_l("x y z", "a b c") == 0.0

    def test_empty_candidate_scores_zero(self):
        assert rouge_l("", "a b c") == 0.0

    def test_both_empty_scores_one(self):
        assert rouge_l("", "") == 1.0

    def test_handles_long_input_without_recursion_error(self):
        # Implemented iteratively; a recursive LCS would blow the stack here.
        long_a = " ".join(str(i) for i in range(600))
        long_b = " ".join(str(i) for i in range(300, 900))
        assert 0.0 < rouge_l(long_a, long_b) < 1.0


class TestBleu:
    def test_identical_text_scores_one(self):
        assert bleu("the cat sat on the mat", "the cat sat on the mat") == pytest.approx(1.0)

    def test_no_unigram_overlap_scores_zero(self):
        # Smoothing must not manufacture a positive score for unrelated text.
        assert bleu("completely different words", "the cat sat") == 0.0

    def test_partial_overlap_scores_between(self):
        score = bleu("the cat sat on a rug", "the cat sat on the mat")
        assert 0.0 < score < 1.0

    def test_brevity_penalty_punishes_truncation(self):
        # Without the penalty, one perfectly-precise word would score highly.
        assert bleu("the", "the cat sat on the mat") < 0.5

    def test_smoothing_keeps_short_matches_scoreable(self):
        # Unsmoothed BLEU is 0 here because no 4-gram matches, making the metric
        # useless for ranking short outputs.
        assert bleu("the cat", "the cat") > 0.0

    def test_empty_candidate_scores_zero(self):
        assert bleu("", "the cat") == 0.0


class TestTokenF1:
    def test_identical_text_scores_one(self):
        assert token_f1("the cat sat", "the cat sat") == 1.0

    def test_order_insensitive(self):
        # The complement to ROUGE-L, which is order-sensitive.
        assert token_f1("sat cat the", "the cat sat") == 1.0

    def test_punishes_padding_unlike_rouge(self):
        # Recall is perfect but precision is not, so F1 drops — the difference
        # from ROUGE-N that makes reporting both worthwhile.
        assert token_f1("the cat sat on the mat today", "the cat sat") < 1.0

    def test_disjoint_scores_zero(self):
        assert token_f1("x y", "a b") == 0.0

    def test_empty_candidate_scores_zero(self):
        assert token_f1("", "a b") == 0.0


class TestNormalizedExactMatch:
    def test_ignores_case_and_punctuation(self):
        assert normalized_exact_match("Hello, world!", "hello world") == 1.0

    def test_different_text_scores_zero(self):
        assert normalized_exact_match("hello there", "hello world") == 0.0
