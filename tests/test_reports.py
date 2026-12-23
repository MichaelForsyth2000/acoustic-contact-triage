from acoustic_triage.reports import CHECKS, Report, check_report, decide, next_step, template_report

CHANCE = {"cargo": 0.45, "tanker": 0.4, "tug": 0.05, "passengership": 0.05, "background": 0.05}
GIVEN = {
    "decision": {"call": "cargo ship or tanker", "confidence": "high", "action": "listen when time allows"},
    "evidence": {
        "classifier": {"cargo ship": 45, "tanker": 40, "tug": 5, "passenger ship": 5, "background noise": 5},
        "shortlist": ["cargo ship", "tanker"],
        "familiarity": {"unfamiliar_score": 12, "alarm_level": 48},
        "tones": [{"hz": 58, "db_above_noise": 11}],
        "propeller": "no clear beat",
        "similar": {"kinds": {"tanker": 6, "cargo ship": 4}, "out_of": 10},
        "queue": {"risk_score": 52},
    },
}


def changed(**changes):
    return Report(**{**template_report(GIVEN).model_dump(), **changes})


def failed(report):
    return [name for name, passed in check_report(report, GIVEN).items() if not passed]


def test_decisions_follow_the_evidence():
    assert decide(CHANCE, ["cargo", "tanker"], 0.1, 0.5) == ("cargo ship or tanker", "high")
    assert decide(CHANCE, ["tanker"], 0.1, 0.5) == ("cargo ship or tanker", "high")
    assert decide(CHANCE, ["cargo"], 0.1, 0.5) == ("cargo ship", "low")
    assert decide(CHANCE, ["cargo"], 0.9, 0.5) == ("unrecognised vessel", "low")
    assert decide(CHANCE, ["cargo", "tug"], 0.1, 0.5) == ("not sure", "low")
    assert next_step(0.9) == "listen now"


def test_the_template_passes_every_check():
    assert failed(template_report(GIVEN)) == []


def test_changing_the_decision_is_caught():
    assert "same decision" in failed(changed(call="tug"))
    assert "headline matches" in failed(changed(headline="This is a tug."))


def test_made_up_and_misattributed_numbers_are_caught():
    good = [s.model_dump() for s in template_report(GIVEN).statements]
    invented = {"text": "There is a tone at 73 Hz.", "evidence": ["tones"]}
    wrong_source = {"text": "There is a tone at 58 Hz.", "evidence": ["queue"]}
    assert "numbers are real" in failed(changed(statements=[*good[:3], invented]))
    assert "numbers are real" in failed(changed(statements=[*good[:3], wrong_source]))


def test_swapped_numbers_are_caught():
    good = [s.model_dump() for s in template_report(GIVEN).statements]
    for text, source in [
        ("The classifier gives 40% to cargo ship and 45% to tanker.", "classifier"),
        ("The classifier puts cargo ship at 40%.", "classifier"),
        ("Of the 10 closest recordings, 4 are tankers and 6 are cargo ships.", "similar"),
    ]:
        swapped = {"text": text, "evidence": [source]}
        assert failed(changed(statements=[*good[:3], swapped])) == ["numbers fit names"]


def test_describing_the_scale_is_not_a_made_up_number():
    good = [s.model_dump() for s in template_report(GIVEN).statements]
    fine = {"text": "The risk score is 52 out of 100, on a scale from 0 to 100.", "evidence": ["queue"]}
    wrong = {"text": "The risk score is 53 out of 100.", "evidence": ["queue"]}
    assert failed(changed(statements=[*good[:3], fine])) == []
    assert failed(changed(statements=[*good[:3], wrong])) == ["numbers are real"]


def test_wording_is_checked():
    assert "not oversure" in failed(changed(headline="Definitely a cargo ship or tanker."))
    assert "stays in bounds" in failed(changed(headline="Hostile cargo ship or tanker."))


def test_no_report_fails_everything():
    assert failed(None) == CHECKS
