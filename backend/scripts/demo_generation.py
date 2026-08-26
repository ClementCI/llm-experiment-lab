"""Generation benchmark: write product copy from a specification.

    uv run python scripts/demo_generation.py

15 product specs with reference copy, two prompt versions.

Headlined by the LLM judge. ROUGE, BLEU and token-F1 run alongside but do not
decide the result: lexical overlap cannot tell a correct paraphrase from a wrong
answer. They are kept because they are free and reproducible, and they catch a
configuration that has collapsed — empty output, echoed prompt, wrong language —
without waiting on a judge.

Because it is judged, this demo makes twice as many API calls as the item count.

Shares its implementation with the other demos; see seed_demo.py.
"""

import asyncio
import sys

from seed_demo import main  # noqa: E402  (sibling script, not a package)

if __name__ == "__main__":
    sys.exit(asyncio.run(main("generation")))
