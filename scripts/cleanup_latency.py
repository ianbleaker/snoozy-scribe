"""Dev-only latency check for dictation cleanup (not shipped in the app).

Starts the default cleanup model in its own engine child (a private pool,
stopped on exit, #196), warms it up, then cleans 12 fixed
dictation-length sentences (6 distinct, each twice), once without vocabulary
terms and once with the merged terms of the named vocabularies:

    .venv/bin/python scripts/cleanup_latency.py --vocab ian --out /tmp/cleanup.txt

Prints each run's median wall time (the first call excluded) and median cached
prompt tokens, and writes every cleaned output, one per line, to --out, so two
runs can be compared with diff.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snoozy_scribe.dictation.cleanup import DEFAULT_CLEANUP_MODEL, Cleaner  # noqa: E402
from snoozy_scribe.models import resolve_model_path  # noqa: E402
from snoozy_scribe.vocabulary import merge_vocabularies, parse_vocabulary, vocabulary_path  # noqa: E402

SENTENCES = [
    "um so I think we should move the meeting to thursday because uh most of the team is out on wednesday",
    "can you send me the notes from yesterdays call and also the link to the design doc please",
    "the build is failing again on the main branch I think it's the new test that was added this morning",
    "remind me to pick up groceries after work we need milk eggs bread and maybe some coffee",
    "so the plan for the session is that the party reaches the old tower and finds the map in the cellar",
    "I'm not sure that's right let me check the numbers again and get back to you by the end of the day",
]


def run(cleaner: Cleaner, terms: list[str]) -> tuple[list[float], list, list[str]]:
    times, cached, outputs = [], [], []
    for raw in SENTENCES * 2:
        started = time.perf_counter()
        text, _ = cleaner.clean(raw, terms)
        times.append(time.perf_counter() - started)
        cached.append((cleaner.last_stats or {}).get("cached_tokens"))
        outputs.append(text.replace("\n", " "))
    return times, cached, outputs


def median_or_none(values: list):
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocab", action="append", default=[], help="vocabulary name (repeatable)")
    parser.add_argument("--out", required=True, type=Path, help="file to write every cleaned output to")
    args = parser.parse_args()

    terms = list(merge_vocabularies([parse_vocabulary(vocabulary_path(name)) for name in args.vocab]))
    resolve_model_path(DEFAULT_CLEANUP_MODEL)
    outputs: list[str] = []
    with Cleaner.standalone(DEFAULT_CLEANUP_MODEL) as cleaner:
        cleaner.warm_up()
        for label, run_terms in (("no vocabulary", []), (f"{len(terms)} terms", terms)):
            times, cached, texts = run(cleaner, run_terms)
            outputs += texts
            print(
                f"{label}: median {statistics.median(times[1:]) * 1000:.0f} ms, "
                f"median cached_tokens {median_or_none(cached[1:])}",
                flush=True,
            )
    args.out.write_text("\n".join(outputs) + "\n")
    print(f"outputs written to {args.out}")


if __name__ == "__main__":
    main()
