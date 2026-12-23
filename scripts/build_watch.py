"""Prepare a pretend watch of 40 contacts for the operator screen, with a report for each.

    python3 scripts/build_watch.py               reports from my fine-tuned model
    python3 scripts/build_watch.py --template    reports from the template, needs no model
"""
import argparse
import json

import numpy as np

from acoustic_triage.data import EVIDENCE
from acoustic_triage.watch import WATCH, safe_report

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--template", action="store_true")
args = parser.parse_args()

records = [r for r in map(json.loads, EVIDENCE.read_text().splitlines()) if r["fold"] == 1]  # ships nothing learned from
random = np.random.default_rng(1)
chosen = []
for kind in sorted({r["really"] for r in records}):
    group = [r for r in records if r["really"] == kind]
    chosen += [group[i] for i in random.choice(len(group), min(5, len(group)), replace=False)]
random.shuffle(chosen)

if not args.template:
    from mlx_lm import load

    from acoustic_triage.local_writer import ADAPTER, MODEL, local_report

    model, tokenizer = load(MODEL, adapter_path=ADAPTER)

used = {}
for n, r in enumerate(chosen, start=1):
    given = {"decision": r["decision"], "evidence": r["evidence"]}
    report = None if args.template else local_report(given, model, tokenizer)[0]
    report, writer = safe_report(report, given)
    r.update(name=f"C{n:02d}", report=report.model_dump(), writer=writer)
    used[writer] = used.get(writer, 0) + 1
    print(f"\r{n} of {len(chosen)} reports written", end="", flush=True)
WATCH.write_text(json.dumps(chosen, indent=1) + "\n")
print(f"\nSaved {WATCH}. Reports used: {used}")
