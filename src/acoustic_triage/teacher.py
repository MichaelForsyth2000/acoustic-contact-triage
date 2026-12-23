"""Write good example reports from rules, for a small language model to learn from.

The rules pick the points that matter and the wording varies, so the model learns
how to explain a contact and not one fixed sentence.
"""
import copy
import random

from acoustic_triage.reports import Report, Statement, spoken

SAME_IN_PLURAL = {"background noise", "pleasure craft"}


def many(n, kind):
    return f"{n} {kind}" if n == 1 or kind in SAME_IN_PLURAL else f"{n} {kind}s"


def listed(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def verdict(given):
    """Do the closest past recordings back up the call? Worked out in code, so no model has to count."""
    call, sound = given["decision"]["call"], given["evidence"]
    if call == "cargo ship or tanker":
        named, fits = ["cargo ship", "tanker"], "fit the call"
    elif call == "not sure":
        named, fits = sound["shortlist"], "fit the shortlist"
    elif call == "unrecognised vessel":
        named = [spoken(kind) for kind in ["fishing", "pleasurecraft", "sailing"]]
        fits = "are kinds the classifier never learned"
    else:
        named, fits = [call], "fit the call"
    agree = sum(n for kind, n in sound["similar"]["kinds"].items() if kind in named)
    return "all" if agree == 10 else "most" if agree >= 6 else "mixed", fits


def with_verdict(given):
    """The same evidence, with the answer about past recordings written in."""
    given = copy.deepcopy(given)
    how_many, fits = verdict(given)
    given["evidence"]["similar"]["verdict"] = "mixed" if how_many == "mixed" else f"{how_many} {fits}"
    return given


def right_conclusion(report, given):
    """Did the report say what the past recordings really show? Only reads the teacher's own phrases."""
    text = " ".join(s.text for s in report.statements) if report else ""
    for how_many, phrase in [("all", "All of the closest"), ("most", "Most of the closest"),
                             ("mixed", "recordings are mixed"), ("mixed", "recordings do not settle it")]:
        if phrase in text:
            return how_many == verdict(given)[0]
    return False


def teacher_report(given, seed=0):
    pick = random.Random(seed).choice
    decision, sound = given["decision"], given["evidence"]
    call = decision["call"]
    shares = sorted(sound["classifier"].items(), key=lambda item: -item[1])
    (first, a), (second, b) = shares[:2]
    shortlist = [] if sound["shortlist"] == "empty" else sound["shortlist"]

    if call == "not sure":
        headline = pick(["The call on this contact is not sure.", "The system is not sure what this contact is."])
    elif call == "background noise":
        headline = pick(["This contact sounds like background noise.", "The call is background noise."])
    else:
        article = "an" if call[0] in "aeiou" else "a"
        headline = pick([f"This contact is called {article} {call}.", f"The call is {article} {call}."])

    said = pick([f"The classifier puts {first} at {a}% and {second} at {b}%",
                 f"The classifier gives {a}% to {first} and {b}% to {second}"])
    if len(shortlist) > 1:
        said += f", and the shortlist still holds {listed(shortlist)}"
    elif shortlist:
        said += f", and {shortlist[0]} is the only kind on the shortlist"
    lines = [(said + ".", ["classifier", "shortlist"] if shortlist else ["classifier"])]

    names = listed([many(n, kind) for kind, n in sound["similar"]["kinds"].items()])
    how_many, fits = verdict(given)
    if how_many == "all":
        text = f"All of the closest past recordings {fits}: {names}."
    elif how_many == "most":
        text = f"Most of the closest past recordings {fits}, but not all: {names}."
    else:
        text = pick([f"Pointing the other way, the closest past recordings are mixed: {names}.",
                     f"The closest past recordings do not settle it: {names}."])
    lines.append((text, ["similar"]))

    score, alarm = sound["familiarity"]["unfamiliar_score"], sound["familiarity"]["alarm_level"]
    if call == "unrecognised vessel":
        text = pick([f"The unfamiliar score of {score} has reached the alarm level of {alarm}, so it may be a kind the system never learned.",
                     f"It sounds unfamiliar, scoring {score} against an alarm level of {alarm}."])
    else:
        text = pick([f"The unfamiliar score of {score} does not pass the alarm level of {alarm}, so it is not flagged as unfamiliar.",
                     f"It is not flagged as unfamiliar, scoring {score} against an alarm level of {alarm}."])
    lines.append((text, ["familiarity"]))

    tones, beat = sound["tones"], sound["propeller"]
    heard = "There are no clear tones" if isinstance(tones, str) else (
        f"The clearest tone is at {tones[0]['hz']} Hz, {tones[0]['db_above_noise']} dB above the noise")
    pulse = "no clear propeller beat" if isinstance(beat, str) else (
        f"a propeller beat of {beat['pulses_per_second']} pulses per second")
    lines.append((f"{heard}, and there is {pulse}.", ["tones", "propeller"]))

    risk = sound["queue"]["risk_score"]
    lines.append((pick([f"The risk score is {risk}, so the advice is to {decision['action']}.",
                        f"With a risk score of {risk}, the next step is to {decision['action']}."]), ["queue"]))
    return Report(headline=headline, **decision, statements=[Statement(text=t, evidence=ids) for t, ids in lines])
