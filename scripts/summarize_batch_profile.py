"""Summarize KVCOMPASS_BATCH ranges in one exported Chrome profiler trace (JSON or gzip)."""

import argparse
import gzip
import json

from kvcompass_ascend.batch_profile import summarize

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trace", required=True, help="One worker's trace_view.json[.gz], not aggregated op CSV")
args = parser.parse_args()
opener = gzip.open if args.trace.endswith(".gz") else open
with opener(args.trace, "rt", encoding="utf-8") as stream:
    data = json.load(stream)
result = summarize(data if isinstance(data, list) else data["traceEvents"])
print(json.dumps(result, indent=2))
if not result["labelled_forwards"] or result["unavailable"]:
    raise SystemExit("Batch shape evidence incomplete; inspect unavailable ranges / profiling window")
