import copy

from test_reports import GIVEN

from acoustic_triage.local_writer import read_report
from acoustic_triage.reports import check_report
from acoustic_triage.teacher import right_conclusion, teacher_report, verdict, with_verdict


def test_lessons_pass_every_check_whatever_the_wording():
    unknown = copy.deepcopy(GIVEN)
    unknown["decision"] = {"call": "unrecognised vessel", "confidence": "low", "action": "listen now"}
    unknown["evidence"].update(shortlist="empty", tones="no clear tones", familiarity={"unfamiliar_score": 70, "alarm_level": 48},
                               propeller={"pulses_per_second": 2.5, "db_above_noise": 16})
    for given in [GIVEN, unknown]:
        for seed in range(30):
            report = teacher_report(given, seed)
            assert all(check_report(report, given).values())
            assert right_conclusion(report, given)


def test_a_wrong_conclusion_is_caught():
    disagree = copy.deepcopy(GIVEN)
    disagree["evidence"]["similar"]["kinds"] = {"background noise": 9, "tanker": 1}
    assert verdict(GIVEN) == ("all", "fit the call")
    assert verdict(disagree)[0] == "mixed"
    assert with_verdict(disagree)["evidence"]["similar"]["verdict"] == "mixed"
    assert not right_conclusion(teacher_report(GIVEN), disagree)


def test_a_reply_is_read_even_with_words_around_it():
    report = teacher_report(GIVEN)
    assert read_report(f"Here you go:\n```json\n{report.model_dump_json()}\n```") == report


def test_a_broken_reply_gives_no_report():
    assert read_report("I think it is a tanker.") is None
    assert read_report('{"headline": "A tanker."') is None
    assert read_report('{"headline": "A tanker."}') is None
