"""Fine-tune the small language model on the lessons, with LoRA.

LoRA leaves the model's own weights alone and trains a small add-on beside them.

    python3 scripts/train_writer.py --lessons 40    a short timing trial
    python3 scripts/train_writer.py                 the full run
"""
import argparse
import subprocess
import sys

from acoustic_triage.local_writer import ADAPTER, MODEL

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--lessons", type=int, default=1200, help="how many lessons to learn from")
args = parser.parse_args()

BATCH = 2
settings = {
    "--model": MODEL,
    "--data": "data/processed/lessons",
    "--adapter-path": ADAPTER if args.lessons >= 1200 else "models/writer_trial",
    "--batch-size": BATCH,
    "--iters": args.lessons // BATCH,
    "--learning-rate": 1e-4,
    "--num-layers": 16,  # train the add-on for the last 16 of 28 layers
    "--val-batches": 20,
    "--steps-per-eval": 100,
    "--steps-per-report": 10,
    "--seed": 0,
}
flags = [str(part) for pair in settings.items() for part in pair]
# --mask-prompt: only learn to write the report, not to repeat the evidence
subprocess.run([sys.executable, "-m", "mlx_lm", "lora", "--train", "--mask-prompt", *flags], check=True)
