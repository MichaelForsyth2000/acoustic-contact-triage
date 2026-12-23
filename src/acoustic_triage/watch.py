"""What the operator screen needs besides the pictures: a safe report, and a record of what the operator said."""
from datetime import datetime
from pathlib import Path

import pandas as pd

from acoustic_triage.data import CLASSES, UNKNOWN
from acoustic_triage.reports import check_report, spoken, template_report
from acoustic_triage.teacher import right_conclusion

WATCH = Path("data/processed/watch.json")
REVIEWS = Path("data/processed/reviews.csv")
KINDS = [spoken(kind) for kind in [*CLASSES, *UNKNOWN]]


def safe_report(report, given):
    """Use the model's report only if it passes every check. Otherwise the operator sees the template."""
    if report and all(check_report(report, given).values()) and right_conclusion(report, given):
        return report, "small model"
    return template_report(given), "template"


def was_right(answer, really):
    """True, False, or None if the answer didn't commit to anything."""
    really = spoken(really)
    if answer == "not sure":
        return None
    if answer == "cargo ship or tanker":
        return really in ("cargo ship", "tanker")
    if answer == "unrecognised vessel":
        return really in [spoken(kind) for kind in UNKNOWN]
    return answer == really


def load_reviews(path=REVIEWS):
    if not Path(path).exists():
        return {}
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    return dict(zip(rows["contact"], rows["answer"]))  # the newest answer wins


def save_review(contact, answer, suggested, path=REVIEWS):
    """Add one line. Nothing is ever overwritten, so there's a full record of who changed what."""
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "contact": contact,
                         "suggested": suggested, "answer": answer}])
    row.to_csv(path, mode="a", header=not Path(path).exists(), index=False)
