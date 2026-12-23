"""Write the lessons for the small language model: evidence in, good report out.

Every example comes from folds 2 to 5, so no ship in the test (fold 1) is ever seen.
"""
import json
from pathlib import Path

import numpy as np

from acoustic_triage.data import EVIDENCE
from acoustic_triage.local_writer import conversation
from acoustic_triage.reports import check_report
from acoustic_triage.teacher import right_conclusion, teacher_report

OUT = Path("data/processed/lessons")
SIZES = {"train": ([3, 4, 5], 150), "valid": ([2], 12)}  # folds to use, contacts of each kind

records = [json.loads(line) for line in EVIDENCE.read_text().splitlines()]
random = np.random.default_rng(0)
OUT.mkdir(parents=True, exist_ok=True)
for name, (folds, each) in SIZES.items():
    chosen = []
    for kind in sorted({r["really"] for r in records}):
        group = [r for r in records if r["really"] == kind and r["fold"] in folds]
        chosen += [group[i] for i in random.choice(len(group), min(each, len(group)), replace=False)]
    lessons = []
    for seed, r in enumerate(chosen):
        given = {"decision": r["decision"], "evidence": r["evidence"]}
        report = teacher_report(given, seed)
        checks = {**check_report(report, given), "right conclusion": right_conclusion(report, given)}
        assert all(checks.values()), f"{r['contact']} fails its own check: {checks}\n{report}"
        lessons.append({"messages": [*conversation(given), {"role": "assistant", "content": report.model_dump_json()}]})
    (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(x) for x in lessons) + "\n")
    print(f"{name}: {len(lessons)} lessons, every one passes the checks")
print("\nOne example answer:\n" + json.dumps(json.loads(lessons[0]["messages"][-1]["content"]), indent=1))
