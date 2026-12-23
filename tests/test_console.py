"""Open the operator screen on one made-up contact and use it the way a person would."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest

from acoustic_triage.data import RAW
from acoustic_triage.features import RATE
from acoustic_triage.reports import template_report
from acoustic_triage.watch import WATCH, load_reviews

SCREEN = Path(__file__).parents[1] / "app" / "console.py"


def pretend_watch():
    """One contact whose recording is five seconds of made-up noise."""
    (RAW / "audio").mkdir(parents=True)
    noise = np.random.default_rng(0).normal(0, 0.1, 5 * RATE)
    sf.write(RAW / "audio/noise.wav", noise, RATE)
    given = {
        "decision": {"call": "tug", "confidence": "high", "action": "accept the automatic answer"},
        "evidence": {
            "classifier": {"tug": 80, "cargo ship": 20},
            "shortlist": ["tug"],
            "familiarity": {"unfamiliar_score": 10, "alarm_level": 50},
            "similar": {"kinds": {"tug": 10}, "out_of": 10},
            "queue": {"risk_score": 20},
        },
    }
    contact = {
        "contact": "123_20200101", "name": "C01", "really": "tug", "clip": "audio/noise.wav",
        "matches": [{"clip": "audio/noise.wav", "kind": "tug", "date": "20200101"}],
        "report": template_report(given).model_dump(), "writer": "template", **given,
    }
    WATCH.parent.mkdir(parents=True)
    WATCH.write_text(json.dumps([contact]))


def test_the_screen_shows_a_contact_and_saves_the_answer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pretend_watch()
    screen = AppTest.from_file(SCREEN, default_timeout=60).run()
    assert not screen.exception
    assert screen.subheader[0].value == "C01: tug"

    screen.button_group[1].set_value("tug")
    screen.button[0].click().run()
    assert not screen.exception
    assert load_reviews() == {"123_20200101": "tug"}
    assert screen.metric[0].value == "1 of 1"


def test_the_screen_says_what_to_do_when_there_is_no_watch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    screen = AppTest.from_file(SCREEN, default_timeout=60).run()
    assert "build_watch.py" in screen.error[0].value
