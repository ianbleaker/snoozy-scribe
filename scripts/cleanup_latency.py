"""Dev-only latency check for dictation cleanup (not shipped in the app).

Starts a cleanup model (--model, default: the dictation default) in its own
engine child (a private pool, stopped on exit, #196), warms it up, then cleans
the inputs once without vocabulary terms and once with the merged terms of the
named vocabularies. The inputs are --input (one raw dictation per line) or, by
default, 12 fixed dictation-length sentences (6 distinct, each twice):

    .venv/bin/python scripts/cleanup_latency.py --model <repo> --input dictations.txt \
        --vocab ian --out /tmp/cleanup.jsonl

Prints each run's median and p90 wall time (the first call excluded), median
cached prompt tokens and fallback count, and writes every result to --out as
JSON lines {"raw", "cleaned", "fallback", "ms"}, so two models can be compared.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snoozy_scribe.dictation.cleanup import Cleaner  # noqa: E402
from snoozy_scribe.local_llm import default_cleanup_model  # noqa: E402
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


def run(cleaner: Cleaner, inputs: list[str], terms: list[str]) -> tuple[list[float], list, list[dict]]:
    times, cached, results = [], [], []
    for raw in inputs:
        started = time.perf_counter()
        text, fallback = cleaner.clean(raw, terms)
        elapsed = time.perf_counter() - started
        times.append(elapsed)
        cached.append((cleaner.last_stats or {}).get("cached_tokens"))
        results.append({"raw": raw, "cleaned": text, "fallback": fallback, "ms": round(elapsed * 1000)})
    return times, cached, results


def median_or_none(values: list):
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocab", action="append", default=[], help="vocabulary name (repeatable)")
    parser.add_argument("--model", default=default_cleanup_model(), help="cleanup model repo (default: %(default)s)")
    parser.add_argument("--input", type=Path, help="file with one raw dictation per line (default: built-in sentences)")
    parser.add_argument("--out", required=True, type=Path, help="JSON-lines file to write every result to")
    args = parser.parse_args()

    if args.input:
        inputs = [line.strip() for line in args.input.read_text().splitlines() if line.strip()]
    else:
        inputs = SENTENCES * 2
    terms = list(merge_vocabularies([parse_vocabulary(vocabulary_path(name)) for name in args.vocab]))
    resolve_model_path(args.model)
    results: list[dict] = []
    with Cleaner.standalone(args.model) as cleaner:
        cleaner.warm_up()
        for label, run_terms in (("no vocabulary", []), (f"{len(terms)} terms", terms)):
            times, cached, run_results = run(cleaner, inputs, run_terms)
            results += run_results
            timed = times[1:] or times
            p90 = statistics.quantiles(timed, n=10)[-1] if len(timed) > 1 else timed[0]
            print(
                f"{label}: median {statistics.median(timed) * 1000:.0f} ms, p90 {p90 * 1000:.0f} ms, "
                f"median cached_tokens {median_or_none(cached[1:])}, "
                f"fallbacks {sum(r['fallback'] for r in run_results)}/{len(run_results)}",
                flush=True,
            )
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    print(f"results written to {args.out}")


if __name__ == "__main__":
    main()
