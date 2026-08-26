"""Extraction benchmark: pull structured fields out of invoices.

    uv run python scripts/demo_extraction.py

18 invoices, two prompt versions. Scored by field-level accuracy and, because
the configuration declares an output schema, by schema conformance too.

The dataset is built to discriminate rather than flatter: multi-currency
documents, European thousands separators, and totals that follow a credit note.

Shares its implementation with the other demos; see seed_demo.py.
"""

import asyncio
import sys

from seed_demo import main  # noqa: E402  (sibling script, not a package)

if __name__ == "__main__":
    sys.exit(asyncio.run(main("extraction")))
