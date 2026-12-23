# Acoustic contact triage: the full story

## The question

A sonar operator can have more contacts than time. Can a machine learning system help them listen to the right ones first, without pretending to know more than it does?

I tried to build the whole path from raw sound to an operator's decision, and to find out where it fails. The README has the short version.

## The data

I used [UniqueShip](https://zenodo.org/records/24511980), a public set of underwater recordings from Ocean Networks Canada. I first planned to use DeepShip, but only 63 of its roughly 611 recordings were publicly available and it had no clear licence.

I trained on five kinds: cargo ships, tankers, tugs, passenger ships and background noise. That gave me 18,003 five-second clips from 3,162 vessels. I kept fishing boats, pleasure craft and sailing boats back (10,802 clips) to play the part of vessels the system had never been taught.

## Testing it honestly

This was the most important choice in the project. I scored the same random forest three ways:

| How the clips were split | Accuracy |
|---|---|
| At random | 75.0% |
| Keeping each ship's recordings from one day together | 62.4% |
| Keeping each ship's recordings together | 61.5% |

Most of the drop comes from separating clips recorded on the same day. A model can learn the sound of that day, such as the weather, the distance and the background, instead of the ship. The people who made UniqueShip describe the same problem in [their paper](https://arxiv.org/abs/2609.13659): random splits made two common datasets look 10 to 48 points more accurate.

After this I only trusted results on ships the model had never heard.

## The models

I started with 45 measurements that a sonar operator would recognise: the overall shape of the sound, steady machinery tones (LOFAR) and the beat of the propeller (DEMON). Next I trained a small neural network on pictures of the sound. Then I tried CNN14, a published network trained on about 5,000 hours of everyday sounds.

| Model | Accuracy on unseen ships |
|---|---|
| CNN14 alone | 54.6% |
| Sonar measurements, random forest | 61.5% |
| My neural network | 62.6% |
| Sonar measurements + my network | 63.5% |
| All three | 64.5% |

The simple measurements were hard to beat. My network's lead was small, and on one of the five test groups it lost. CNN14 did badly alone but still added about a point.

Cargo ships and tankers are the biggest problem. Counting them as one kind raises accuracy to about 77%, so later on the system is allowed to say "cargo ship or tanker".

## Knowing when it isn't sure

The combined model was underconfident: it was right more often than it claimed. Correcting that cut the average gap from 9.1 to 1.4 points.

I also used conformal prediction, which turns a single guess into a short list meant to hold the right answer 90% of the time. With one cutoff for everything, the average looked fine but passenger ships only got 76%. A separate cutoff for each kind brought them all to about 90%. An average can hide the group that is being let down.

## Noticing something new

A model trained on five kinds will try to call everything one of those five. I tested three ways to notice something else:

| Method | Fishing caught | Pleasure craft caught | Sailing caught | False alarms |
|---|---|---|---|---|
| Check if the model is unsure | 12% | 11% | 13% | 8% |
| Check if the clip is far from every known kind | 16% | 14% | 10% | 10% |
| Teach it an "other" group from different unknown kinds | 24% | 55% | 41% | 12% |

Checking for doubt barely beat the false alarm rate. Teaching it an "other" group worked much better, but most fishing and sailing boats still got through. Small boats are mostly recorded in summer, so I checked the results using only May to September, and they held up.

## Searching by sound

Every clip gets a fingerprint, so the system can show past recordings that sound alike. Averaged over the eight kinds, 36% of the ten closest matches were the same kind. For passenger ships, about half of the clips found the same ship on a different day. That is useful evidence for an operator, but not proof of anything.

## What to listen to first

I combined doubt and unfamiliarity into one risk score. In a simulation with time to check 30% of contacts, listening to the riskiest first reached 46% of the mistakes, against 30% in the order they arrived. This assumes the operator is right 90% of the time.

I first described the risk score as a percentage. When I checked it on all 7,368 contacts, scores around 50 were wrong only 39% of the time. So it is good for ranking but isn't a probability, and I renamed it.

I also tested whether the model learns faster if it picks what to ask. 900 clips that it was torn between taught it about as much as 1,600 random ones.

## Writing the report

Code makes the decision. A language model only explains it, and has to name the evidence behind each sentence. Code then checks the report: the same decision, real numbers, the right numbers next to the right names, a source for everything, and no overclaiming.

Building this taught me three things:

- **Checks need checking.** On the first full run only 12% of Claude's reports passed the number check. The mistake was in my check, which didn't expect the phrase "out of 100". Once I had fixed it, 38 of 40 passed every check.
- **The evidence matters more than the writer.** When the system said "tanker" alone, it was right for only 42 of 135 contacts, because real traffic has far more cargo ships. It now says "cargo ship or tanker", which is right 98% of the time. That raised the "accept" advice from 77% to 88% right. I chose this rule after seeing the results, so I would want to confirm it on new ships.
- **A simple template is a tough opponent.** It passed 40 out of 40. Language models only make the wording more natural.

## Training my own model

A ship may have no internet, so I fine-tuned Qwen3 0.6B, a small open model, using LoRA on my MacBook. The example reports came from rules I wrote, not from Claude.

Before training, 5 of 40 reports passed. My first trained version looked good, until I added a check on its conclusions. It often said that past recordings supported the decision when they didn't, and only 21 of 40 passed. A model this small couldn't do that comparison reliably. So I let code do the comparison and gave the model the answer to put into words. After that, 39 of 40 passed.

It learned from my rules, so it can't be wiser than they are. What it adds is that it runs offline.

## Keeping it safe to update

A new model has to pass three tests against the current one: clearly more accurate, no kind of vessel more than 3 points worse, and confidence that is still honest.

| Model | Accuracy | Result |
|---|---|---|
| Sonar measurements | 60.3% | Accepted as the first model |
| My neural network | 62.6% | Blocked: 5.8 points worse on passenger ships |
| All three combined | 64.5% | Blocked: confidence wrong by 9.1 points |
| All three, confidence corrected | 64.5% | Accepted |
| Sonar measurements, trained on a tenth of the ships | 53.0% | Blocked |

The first model scores 60.3% here instead of 61.5% because it is a different kind of model on the same measurements.

A monitor also compares incoming sound with normal. It caught all three faults I added:

| Fault | Accuracy | Alarm |
|---|---|---|
| Nothing wrong | 62% | No |
| Everything quieter | 62% | No |
| Electrical hum | 41% | Yes |
| Muffled | 38% | Yes |
| Hiss | 36% | Yes |

![How different the sound is from normal](../figures/drift.png)

On real recordings it went off in three of the four 2023 seasons. Accuracy didn't follow it closely, so an alarm means "check this", not "the model is wrong".

## What I would do next

1. Watch real operators use it, and ask for their answer before showing the suggestion.
2. Test it on hydrophones in a different place.
3. Stop offering "accept" for tugs, where it is only right about half the time.
4. Add a loudness check, so it notices a hydrophone going quiet.
5. Keep back a final set of ships that nobody looks at until the end.

## References

1. Hashemi, C., Stout, T., Hoogs, A. and Parham, J. (2026). *UniqueShip: Mitigating Data Leakage in Acoustic Ship Classification Benchmark Datasets*. [arXiv:2609.13659](https://arxiv.org/abs/2609.13659)
2. Kong, Q. et al. (2020). *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*. [Code](https://github.com/qiuqiangkong/audioset_tagging_cnn) and [weights](https://zenodo.org/records/3987831)
3. Qwen team. [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
4. UK Ministry of Defence. [JSP 936: Dependable Artificial Intelligence in Defence, Part 1](https://www.gov.uk/government/publications/jsp-936-dependable-artificial-intelligence-ai-in-defence-part-1-directive)
