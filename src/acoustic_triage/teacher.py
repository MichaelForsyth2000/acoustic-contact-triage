"""Write good example reports from rules, for a small language model to learn from.

The rules pick the points that matter and the wording varies, so the model learns
how to explain a contact and not one fixed sentence.
"""
import random

from acoustic_triage.reports import Report, Statement, spoken

SAME_IN_PLURAL = {"background noise", "pleasure craft"}


def many(n, kind):
    return f"{n} {kind}" if n == 1 or kind in SAME_IN_PLURAL else f"{n} {kind}s"


def listed(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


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

    # do the closest recordings back the call up?
    if call == "cargo ship or tanker":
        named = {"cargo ship", "tanker"}
    elif call == "not sure":
        named = set(shortlist)
    elif call == "unrecognised vessel":
        named = {spoken(kind) for kind in ["fishing", "pleasurecraft", "sailing"]}  # kinds the classifier never learned
    else:
        named = {call}
    kinds = sound["similar"]["kinds"]
    agree = {kind: n for kind, n in kinds.items() if kind in named}
    differ = {kind: n for kind, n in kinds.items() if kind not in named}
    names = listed([many(n, kind) for kind, n in kinds.items()])
    if not differ:
        text = pick([f"All of the closest past recordings fit this: {names}.", f"The closest past recordings agree: {names}."])
    elif sum(agree.values()) >= 6:
        text = f"Most of the closest past recordings fit this, but not all: {names}."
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
