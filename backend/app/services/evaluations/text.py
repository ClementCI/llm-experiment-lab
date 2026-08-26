"""Lexical overlap metrics for free-form generated text.

Implemented directly rather than pulled from a library: the definitions are
short, the standard packages disagree with each other on tokenisation and
smoothing, and an evaluation platform should be able to say exactly what its
numbers mean.

None of these are semantic. A correct paraphrase sharing no vocabulary with the
reference scores near zero on all of them, which is precisely why the LLM judge
is the primary metric for generation and these are the deterministic complement.
"""

import math
import re
from collections import Counter

# Unicode-aware: \w keeps accented characters, so "société" is one token rather
# than three fragments. Casefolded because surface case is not a quality signal.
_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def _ngrams(tokens: list[str], n: int) -> Counter:
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _clipped_overlap(candidate: Counter, reference: Counter) -> int:
    """Count matches without letting one reference n-gram be matched twice."""
    return sum(min(count, reference[gram]) for gram, count in candidate.items())


def rouge_n(candidate: str, reference: str, n: int = 1) -> float:
    """Recall-oriented n-gram overlap: how much of the reference was covered.

    ROUGE is recall-first by definition — it asks whether the reference content
    made it into the candidate, not whether the candidate padded.
    """
    cand_tokens, ref_tokens = tokenize(candidate), tokenize(reference)
    cand, ref = _ngrams(cand_tokens, n), _ngrams(ref_tokens, n)
    total = sum(ref.values())
    if total == 0:
        # The reference is shorter than n, so it has no n-grams to recall and
        # the ratio is undefined. Falling back to token equality avoids scoring
        # two unrelated short strings as a perfect match purely because neither
        # was long enough to compare.
        return 1.0 if cand_tokens == ref_tokens else 0.0
    return _clipped_overlap(cand, ref) / total


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence, iterative to avoid recursion limits.

    Two rows instead of a full table: references can run to thousands of tokens
    and the full matrix buys nothing when only the length is needed.
    """
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b):
            if token_a == token_b:
                current.append(previous[j] + 1)
            else:
                current.append(max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]


def rouge_l(candidate: str, reference: str, beta: float = 1.2) -> float:
    """F-measure over the longest common subsequence.

    Rewards in-order overlap without demanding contiguity, so it tolerates
    inserted words where ROUGE-2 would not. Beta 1.2 is the ROUGE default and
    weights recall slightly above precision.
    """
    cand, ref = tokenize(candidate), tokenize(reference)
    if not cand and not ref:
        return 1.0
    if not cand or not ref:
        return 0.0

    lcs = _lcs_length(cand, ref)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(cand), lcs / len(ref)
    beta_sq = beta * beta
    return ((1 + beta_sq) * precision * recall) / (recall + beta_sq * precision)


def bleu(candidate: str, reference: str, max_n: int = 4) -> float:
    """Sentence-level BLEU with add-one smoothing on higher-order n-grams.

    Unsmoothed BLEU collapses to zero whenever any n-gram order has no match,
    which for single sentences is most of the time and makes the metric useless
    for ranking. Smoothing keeps short outputs comparable.

    Sentence-level and then averaged across a dataset is not corpus BLEU and
    will not match a corpus-level tool; it is reported per case because every
    other metric here is per case.
    """
    cand, ref = tokenize(candidate), tokenize(reference)
    if not cand or not ref:
        return 1.0 if cand == ref else 0.0

    log_precisions = []
    for n in range(1, max_n + 1):
        cand_grams, ref_grams = _ngrams(cand, n), _ngrams(ref, n)
        total = sum(cand_grams.values())
        if total == 0:
            continue
        overlap = _clipped_overlap(cand_grams, ref_grams)
        # Add-one from order 2 up; order 1 is left exact so a completely
        # unrelated candidate still scores zero rather than a small positive.
        if n == 1:
            if overlap == 0:
                return 0.0
            precision = overlap / total
        else:
            precision = (overlap + 1) / (total + 1)
        log_precisions.append(math.log(precision))

    if not log_precisions:
        return 0.0

    geometric_mean = math.exp(sum(log_precisions) / len(log_precisions))
    # Brevity penalty: without it, emitting one high-confidence word would score
    # perfectly on precision.
    brevity = 1.0 if len(cand) > len(ref) else math.exp(1 - len(ref) / len(cand))
    return geometric_mean * brevity


def token_f1(candidate: str, reference: str) -> float:
    """Bag-of-tokens F1, the standard SQuAD-style answer overlap measure.

    Order-insensitive, so it is the right complement to ROUGE-L rather than a
    duplicate of it.
    """
    cand, ref = Counter(tokenize(candidate)), Counter(tokenize(reference))
    if not cand and not ref:
        return 1.0
    if not cand or not ref:
        return 0.0

    overlap = _clipped_overlap(cand, ref)
    if overlap == 0:
        return 0.0
    precision = overlap / sum(cand.values())
    recall = overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def normalized_exact_match(candidate: str, reference: str) -> float:
    """Exact match after tokenisation, so punctuation and case do not decide it."""
    return 1.0 if tokenize(candidate) == tokenize(reference) else 0.0
