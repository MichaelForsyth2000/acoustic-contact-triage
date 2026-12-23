import copy

from test_reports import GIVEN

from acoustic_triage.local_writer import read_report
from acoustic_triage.reports import check_report
from acoustic_triage.teacher import teacher_report


def test_lessons_pass_every_check_whatever_the_wording():
    unknown = copy.deepcopy(GIVEN)
    unknown["decision"] = {"call": "unrecognised vessel", "confidence": "low", "action": "listen now"}
    unknown["evidence"].update(shortlist="empty", tones="no clear tones", familiarity={"unfamiliar_score": 70, "alarm_level": 48},
                               propeller={"pulses_per_second": 2.5, "db_above_noise": 16})
    for given in [GIVEN, unknown]:
        for seed in range(30):
            assert all(check_report(teacher_report(given, seed), given).values())


def test_a_reply_is_read_even_with_words_around_it():
    report = teacher_report(GIVEN)
    assert read_report(f"Here you go:\n```json\n{report.model_dump_json()}\n```") == report


def test_a_broken_reply_gives_no_report():
    assert read_report("I think it is a tanker.") is None
    assert read_report('{"headline": "A tanker."') is None
    assert read_report('{"headline": "A tanker."}') is None