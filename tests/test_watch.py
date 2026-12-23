from acoustic_triage.reports import template_report
from acoustic_triage.watch import load_reviews, safe_report, save_review, was_right

GIVEN = {
    "decision": {"call": "tug", "confidence": "high", "action": "accept the automatic answer"},
    "evidence": {
        "classifier": {"tug": 80, "cargo ship": 20},
        "shortlist": ["tug"],
        "familiarity": {"unfamiliar_score": 10, "alarm_level": 50},
        "similar": {"kinds": {"tug": 8, "cargo ship": 2}, "out_of": 10},
        "queue": {"risk_score": 20},
    },
}


def test_a_report_that_changes_the_decision_is_swapped_for_the_template():
    bad = template_report(GIVEN).model_copy(update={"headline": "Contact assessed as: tanker."})
    report, writer = safe_report(bad, GIVEN)
    assert writer == "template"
    assert "tug" in report.headline


def test_no_report_also_gives_the_template():
    assert safe_report(None, GIVEN)[1] == "template"


def test_scoring_an_answer():
    assert was_right("tug", "tug") is True
    assert was_right("cargo ship or tanker", "tanker") is True
    assert was_right("unrecognised vessel", "sailing") is True
    assert was_right("unrecognised vessel", "cargo") is False
    assert was_right("not sure", "tug") is None


def test_every_answer_is_kept_and_the_newest_one_counts(tmp_path):
    path = tmp_path / "reviews.csv"
    save_review("123_20200101", "tug", "tanker", path)
    save_review("123_20200101", "cargo ship", "tanker", path)
    assert load_reviews(path) == {"123_20200101": "cargo ship"}
    assert len(path.read_text().splitlines()) == 3
