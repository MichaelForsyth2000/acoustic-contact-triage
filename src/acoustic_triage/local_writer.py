"""Write reports with a small language model on this computer. No internet, no API key."""
import json
import re

from pydantic import ValidationError

from acoustic_triage.reports import INSTRUCTIONS, Report, ask
from acoustic_triage.teacher import with_verdict

MODEL = "Qwen/Qwen3-0.6B"  # 600 million weights, about 1.5 GB, Apache 2.0 licence
ADAPTER = "models/writer"  # what fine-tuning adds to it

# Claude is told the form by the API. A local model has to be told in words.
FORM = """

Reply with JSON only, in this form:
{"headline": "...", "call": "...", "confidence": "low, medium or high", "action": "...",
 "statements": [{"text": "...", "evidence": ["classifier"]}]}
Each evidence list may only use: classifier, shortlist, familiarity, tones, propeller, similar, queue."""


def conversation(evidence):
    return [{"role": "system", "content": INSTRUCTIONS + FORM}, {"role": "user", "content": ask(with_verdict(evidence))}]


def read_report(text):
    """Turn the model's reply into a report, or None if it doesn't fit the form."""
    found = re.search(r"\{.*\}", text, re.DOTALL)  # ignores anything written around the JSON
    try:
        return Report(**json.loads(found[0])) if found else None
    except (json.JSONDecodeError, ValidationError):
        return None


def local_report(evidence, model, tokenizer):
    """Returns the report, or None if there's no usable one, and the raw reply."""
    from mlx_lm import generate

    prompt = tokenizer.apply_chat_template(conversation(evidence), add_generation_prompt=True, enable_thinking=False)
    reply = generate(model, tokenizer, prompt, max_tokens=800)
    return read_report(reply), reply
