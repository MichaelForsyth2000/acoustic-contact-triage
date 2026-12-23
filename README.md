# Acoustic contact triage

[![tests](https://github.com/MichaelForsyth2000/acoustic-contact-triage/actions/workflows/tests.yml/badge.svg)](https://github.com/MichaelForsyth2000/acoustic-contact-triage/actions/workflows/tests.yml)

I built a tool that helps a sonar operator decide what to listen to first. It
listens to underwater recordings of ships, suggests what kind of vessel each one
is, says when it isn't sure, finds similar past recordings, and writes a short
report explaining itself. The report writer includes a small language model I
fine-tuned to run on a laptop with no internet. The operator makes every
decision.

![The operator screen](figures/operator_screen.png)

**The main lesson:** my first model looked 75% accurate, but that fell to 62% on
ships it had never heard. Everything after that is tested on unseen ships.

**Skills:** Python, signal processing (LOFAR and DEMON), PyTorch, scikit-learn,
transfer learning, conformal prediction, open-set recognition, embedding search,
active learning, LLM evaluation, LoRA fine-tuning with MLX, Claude API, MLflow,
drift monitoring, Streamlit, GitHub Actions, responsible AI assurance.

> **Scope:** decision support only, on public recordings of civilian ships. This
> is not a targeting system. It doesn't identify individual ships, and it was
> never trained or tested on military vessels.

## Results

Unless I say otherwise, every number is for ships that weren't in the training data. A contact means one ship on one day. Most numbers come straight from the files in [results/](results/).

**What kind of vessel is it?** Five kinds: cargo ship, tanker, tug, passenger ship and background noise.

| Model | Clips mixed at random | Ships it has never heard |
|---|---|---|
| Sonar measurements + random forest | 75.0% | 61.5% |
| My neural network | 76.6% | 62.6% |
| Both, plus a network pretrained on everyday sounds | not tested | **64.5%** |

If clips are mixed at random, clips of the same ship, often from the same day, end up in both training and testing. The model then gets credit for recognising a recording instead of a kind of vessel. Most of the remaining mistakes are between cargo ships and tankers, which sound almost the same.

![Accuracy with three ways of splitting the data](figures/baselines.png)

**Is it honest about its confidence?** Before I corrected it, its confidence was wrong by 9.1 points on average. Afterwards it was 1.4 points. It can also give a short list that holds the right answer about 90% of the time. With one shared cutoff, that promise failed for passenger ships (76%), so I gave each kind its own.

**Does it notice something it was never taught?** Partly. With about 12% false alarms, it catches 55% of pleasure craft, 41% of sailing boats and 24% of fishing boats. Simply checking whether the model was unsure caught only 11 to 13%.

**Does it save the operator time?** In a simulation where the operator can check 30% of contacts and is right 90% of the time:

| Order | Mistakes reached | Contacts right afterwards |
|---|---|---|
| First come, first served | 30% | 64% |
| Riskiest first | **46%** | **71%** |

![Triage results](figures/triage.png)

**Can a language model explain the decision without making things up?** Code makes the decision first. The model only explains it, and code then checks every number and source.

| Writer | Reports that passed every check |
|---|---|
| Fill-in-the-blanks template | 40 of 40 |
| Claude Opus 5.6 | 38 of 40 |
| Qwen3 0.6B, before my training | 5 of 40 |
| **Qwen3 0.6B, after my training** | **39 of 40** |

My model takes about 3 seconds a report on a MacBook with an M4 chip. If a report fails a check, the screen shows the template instead. The template passes every time, so what the language models add is more natural wording, not more accuracy. I also planted false instructions in 10 records, and neither Claude nor my trained model followed them.

**Can it be updated safely?** A new model has to beat the current one, without getting much worse at any kind of vessel or losing its honest confidence. This check blocked my most accurate model because its confidence was off, and accepted it once I had fixed that. A separate monitor compares incoming sound with normal, and it caught the hum, muffling and hiss I added on purpose.

The full story, including what went wrong, is in [the report](docs/report.md).

## How a company could use it

[docs/deployment.md](docs/deployment.md) is a design for running this on a ship with no internet: what runs where, how new models are approved, and what happens when something breaks. [docs/assurance.md](docs/assurance.md) has a model card, a list of what could go wrong, and how it lines up with the UK MOD's five AI principles.

## How it works

Each step answers one question. Open this to see what every file does.

<details>
<summary><b>The steps and their files</b></summary>

| Step | Question | Files |
|---|---|---|
| 1. Get the recordings | What data do I have, and is it all there? | `scripts/download_data.py` downloads only the classes I need. `scripts/check_data.py` counts clips and ships, and draws an example of each class. |
| 2. Measure what a sonar operator listens for | What makes one ship sound different from another? | `src/acoustic_triage/features.py` measures the overall sound shape, steady machinery tones (LOFAR) and propeller beat (DEMON). `src/acoustic_triage/data.py` lists the clips and their labels. `scripts/build_features.py` runs it on every clip and `scripts/plot_features.py` draws the results. |
| 3. Test it honestly | How well does it work on a ship it has never heard? | `src/acoustic_triage/splits.py` divides the clips three ways. `src/acoustic_triage/baselines.py` holds two simple models and the scoring. `scripts/run_baselines.py` compares them all. |
| 4. Let a network learn from the sound | Can a neural network find something my own measurements miss? | `src/acoustic_triage/pictures.py` turns each clip into a picture of pitch against time. `src/acoustic_triage/cnn.py` is the network and its training. `scripts/build_pictures.py` makes the pictures, `scripts/tune_cnn.py` compares training settings on ships held back from the training part of fold 1, and `scripts/run_cnn.py` gives the final score. |
| 5. Borrow a network that already knows sound | Does listening experience from everyday sounds help with ships? | `src/acoustic_triage/pretrained.py` is CNN14, a published network trained on about 5,000 hours of everyday sounds. `scripts/download_pretrained.py` fetches its weights and checks them. `scripts/build_embeddings.py` describes every clip with it, and `scripts/run_pretrained.py` compares it with my own network and combines them. |
| 6. Say when it isn't sure | Can an operator trust its confidence, and when should a person listen? | `src/acoustic_triage/confidence.py` corrects the percentages and turns one guess into a short list that aims to hold the right answer 90% of the time (conformal prediction). `scripts/run_confidence.py` tests that promise on unseen ships, class by class. |
| 7. Notice what it was never taught | What happens when it hears a kind of vessel it has never been trained on? | `scripts/build_unknowns.py` measures fishing boats, pleasure craft and sailing boats, which the model never learns. `src/acoustic_triage/unknowns.py` has three ways to say "I don't recognise this", and `scripts/run_unknowns.py` compares them. |
| 8. Search by sound | Have I heard something like this before? | `src/acoustic_triage/search.py` gives every clip a fingerprint and finds the closest past recordings. `scripts/run_search.py` checks whether the matches are the same kind of vessel, and `scripts/find_similar.py` shows one search as an operator would see it. |
| 9. Decide what a person hears first | With more contacts than time, which ones matter most, and what can the model learn from the answers? | `src/acoustic_triage/triage.py` scores how likely each automatic answer is to be wrong. `scripts/run_triage.py` simulates a busy watch and compares four ways to order the queue. `scripts/run_active_learning.py` tests whether the model learns faster when it chooses what to ask. |
| 10. Write a contact report | Can a language model explain the decision without making anything up? | `scripts/build_evidence.py` collects what the system knows about each contact. `src/acoustic_triage/reports.py` makes the decision in code, asks for a short report, and checks every number and source in it. `scripts/run_reports.py` compares a fill-in-the-blanks template with Claude, including records with a planted false instruction. |
| 11. Train my own report writer | Can a small model on a laptop, with no internet, do the same job? | `src/acoustic_triage/teacher.py` writes example reports from rules, and `scripts/build_training.py` turns them into lessons. `scripts/train_writer.py` fine-tunes a small open model on them. `src/acoustic_triage/local_writer.py` runs it, and `scripts/run_writers.py` scores it with the same checks as the template and Claude. |
| 12. Guard it and watch it | Should this new model replace the old one, and is the incoming sound still normal? | `src/acoustic_triage/gate.py` lets a new model in only if it is clearly better, loses no kind of vessel and stays honest about its confidence. `scripts/run_gate.py` tries each model and records it in MLflow. `src/acoustic_triage/drift.py` notices when the sound changes, without needing any answers, and `scripts/run_drift.py` tests it on faults I made on purpose and on later years. |
| 13. The operator screen | What would a person actually see and do? | `scripts/build_watch.py` prepares a pretend watch of 40 contacts with a report for each. `src/acoustic_triage/watch.py` swaps in a template if my model's report fails any check, and keeps a record of every answer. `app/console.py` is the screen: the queue, the sound, the evidence, the report and the person's decision. |

The files in `tests/` check each part on made-up sounds where I already know the right answer.

</details>

## Try it yourself

You need Python 3.12 or newer. The tests don't need any recordings, trained models or an API key:

```bash
git clone https://github.com/MichaelForsyth2000/acoustic-contact-triage.git
cd acoustic-contact-triage
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ml,ui]"
pytest
```

To rebuild everything, install all the extras with `pip install -e ".[dev,ml,llm,local,ops,ui]"` and run the scripts in this order. The recordings are about 12 GB. The `local` extra, for my language model, needs a Mac with Apple silicon.

| Part | Scripts, in order |
|---|---|
| Recordings | `download_data.py`, `download_data.py --classes fishing pleasurecraft sailing`, `check_data.py` |
| Models | `build_features.py`, `run_baselines.py`, `build_pictures.py`, `run_cnn.py`, `download_pretrained.py`, `build_embeddings.py`, `run_pretrained.py` |
| Confidence, unknowns and search | `run_confidence.py`, `build_unknowns.py`, `run_unknowns.py`, `run_search.py` |
| Queue | `run_triage.py`, `run_active_learning.py` |
| Reports | `build_evidence.py`, `run_reports.py`, `build_training.py`, `train_writer.py`, `run_writers.py` |
| Safety checks | `run_gate.py`, `run_drift.py` |
| Operator screen | `build_watch.py`, then `streamlit run app/console.py` |

`run_reports.py` is free unless you add `--claude`, which needs an `ANTHROPIC_API_KEY` in your environment. My full run cost $0.67.

## Limits

- All the recordings come from two hydrophones in one part of Canada. I expect it to do worse somewhere else until it is retrained.
- No real operator has used it. The time saved comes from a simulation.
- When it says "accept the automatic answer", it is right for 88% of contacts, but only about half the time for tugs.
- It misses most fishing and sailing boats, so it can't be used to prove that nothing unusual is there.
- The sound monitor ignores loudness, so it wouldn't notice a hydrophone slowly going quiet.
- I used the same test ships throughout. A real release would need a set that nobody had looked at.

## Data and credits

- **Recordings:** [UniqueShip](https://zenodo.org/records/24511980) (Hashemi, Stout, Hoogs and Parham, 2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original audio is from Ocean Networks Canada. The recordings are downloaded by a script and aren't stored here.
- **Pretrained network:** CNN14 from PANNs (Kong et al., 2020). [Weights](https://zenodo.org/records/3987831) CC BY 4.0. My version follows the authors' [MIT-licensed code](https://github.com/qiuqiangkong/audioset_tagging_cnn).
- **Small language model:** [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache 2.0), fine-tuned with [mlx-lm](https://github.com/ml-explore/mlx-lm).

My code is under the MIT licence.
