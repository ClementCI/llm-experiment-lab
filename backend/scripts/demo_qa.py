"""Question-answering benchmark: answer policy questions from a context.

    uv run python scripts/demo_qa.py

15 questions over numbered context passages, two prompt versions. Scored on
answer overlap, groundedness and citation F1, headlined by the LLM judge.

Groundedness asks whether the answer's content words appear in the supplied
context. It catches fabrication, but also penalises a heavy paraphrase, so it is
reported separately rather than folded into correctness. Ungrounded answers are
flagged `hallucination`; missing or invented citations, `wrong_citation`.

The dataset includes questions needing two passages combined, arithmetic over a
passage, and one that is unanswerable from the context — where the correct
behaviour is to say so, and any confident answer is a fabrication.

Because it is judged, this demo makes twice as many API calls as the item count.

Shares its implementation with the other demos; see seed_demo.py.
"""

import asyncio
import sys

from seed_demo import main  # noqa: E402  (sibling script, not a package)

if __name__ == "__main__":
    sys.exit(asyncio.run(main("question_answering")))
