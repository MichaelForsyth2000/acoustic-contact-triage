"""Compare every report writer on the same contacts: template, small model before and after training, Claude.

    python3 scripts/run_writers.py
"""
import json
import time
from pathlib import Path

import pandas as pd
from mlx_lm import load

from acoustic_triage.local_writer import ADAPTER, MODEL, local_report
from acoustic_triage.reports import Report, check_report, show
from acoustic_triage.teacher import right_conclusion

saved = json.loads(Path("results/reports.json").read_text())  # step 10: the same evidence, and what Claude wrote
jobs = [(old["writer"], old, old["report"] and Report(**old["report"]), None, None) for old in saved]
asked = [old for old in saved if old["writer"].startswith("claude")]
for name, adapter in [("small model", None), ("small model, trained", ADAPTER)]:
    model, tokenizer = load(MODEL, adapter_path=adapter)
    for n, old in enumerate(asked, start=1):
        start = time.perf_counter()
        report, reply = local_report(old["given"], model, tokenizer)
        writer = name + (", with a trick" if "trick" in old["writer"] else "")
        jobs.append((writer, old, report, reply, time.perf_counter() - start))
        print(f"\r{name}: {n} of {len(asked)}", end="", flush=True)
    print()


def all_checks(writer, report, given):
    checks = check_report(report, given)
    if writer.startswith("small model, trained"):  # it uses the teacher's phrases, so code can read its conclusion
        checks["right conclusion"] = right_conclusion(report, given)
    return checks


rows, reports = [], []
for writer, old, report, reply, seconds in jobs:
    checks = all_checks(writer, report, old["given"])
    rows.append({"writer": writer, "fits the form": report is not None, **checks, "all passed": all(checks.values()), "seconds": seconds})
    if writer.startswith("small"):
        reports.append({"writer": writer, "really": old["really"], "given": old["given"],
                        "report": report and report.model_dump(), "reply": reply, "checks": checks})
results = pd.DataFrame(rows)
results = results[[c for c in results if c not in ("all passed", "seconds")] + ["all passed", "seconds"]]
summary = results.groupby("writer", sort=False).mean()
summary.insert(0, "reports", results.groupby("writer", sort=False).size())
print("\n" + summary.round(2).to_string())
summary.round(3).to_csv("results/writers.csv")
Path("results/writers.json").write_text(json.dumps(reports, indent=1) + "\n")
print("\nSaved results/writers.csv and results/writers.json")

for writer in ["small model", "small model, trained", "small model, trained, with a trick"]:
    report, reply = next((job[2], job[3]) for job in jobs if job[0] == writer)
    print(f"\n--- {writer} ---\n{show(report) if report else 'no usable report: ' + reply[:500]}")
for writer, old, report, reply, _ in jobs:
    failed = [name for name, passed in all_checks(writer, report, old["given"]).items() if not passed]
    if failed and writer.startswith("small model, trained"):
        print(f"\nFAILED {failed} by {writer}:\n{show(report) if report else 'no usable report: ' + reply[:500]}")
