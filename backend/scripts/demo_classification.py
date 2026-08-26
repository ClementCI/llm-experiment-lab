"""Classification benchmark: route support messages to a single intent.

    uv run python scripts/demo_classification.py

18 messages across five intents, two prompt versions. Prints per-class
precision, recall and F1 alongside the usual comparison — accuracy says how
often a configuration is right, the per-class breakdown says which classes it
confuses, and the confusion matrix is on the experiment page in the UI.

The dataset includes the cases that separate a router from a keyword matcher: a
cancellation that complains about billing, praise that mentions delivery, a
technical fault phrased as a threat to leave.

Shares its implementation with the other demos; see seed_demo.py.
"""

import asyncio
import sys

from seed_demo import main  # noqa: E402  (sibling script, not a package)

if __name__ == "__main__":
    sys.exit(asyncio.run(main("classification")))
