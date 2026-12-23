# Model card and safety notes

I wrote this to practise the kind of evidence a defence customer would ask for. It follows the themes of the UK MOD's [JSP 936, Dependable AI in Defence](https://www.gov.uk/government/publications/jsp-936-dependable-artificial-intelligence-ai-in-defence-part-1-directive). It is my own assessment. Nobody has reviewed or approved it, and it doesn't claim that the project complies.

## Model card

**What it is for:** helping a trained operator decide which underwater contacts to listen to first.

**What it is not for:** choosing targets, triggering any action by itself, identifying a particular ship, or being the only source for a decision.

**What it knows:** cargo ships, tankers, tugs, passenger ships and background noise. It can also say it doesn't recognise something.

**Data:** [UniqueShip](https://zenodo.org/records/24511980), CC BY 4.0. I used 18,003 five-second clips from 3,162 vessels, recorded by Ocean Networks Canada between 2016 and 2023. Another 10,802 clips of fishing boats, pleasure craft and sailing boats test what happens with kinds it wasn't taught. The data has no military vessels.

**How it was tested:** always on ships that weren't in the training data.

| Measure | Result |
|---|---|
| Kind of vessel right, clip by clip | 64.5% |
| Average gap between confidence and accuracy | 1.4 points |
| Short list contains the right answer | 90%, and about the same for every kind |
| Kinds it was never taught, caught as unfamiliar | Pleasure craft 55%, sailing boats 41%, fishing boats 24%, with about 12% false alarms |
| When it says "accept the automatic answer", how often the answer is right | 88% |

**It is not equally good at everything.** It finds 90% of background noise and 71% of tugs, but only 59% of cargo ships, 57% of tankers and 45% of passenger ships. Cargo ships and tankers sound so alike that it often reports "cargo ship or tanker".

## What could go wrong

| Hazard | What I found | What reduces it | What is left |
|---|---|---|---|
| The operator trusts a wrong suggestion | "Accept" is still wrong for 12% of contacts, and for about half of the tugs | Confidence, short list and risk score on screen, and a person decides | High for tugs. I would stop offering "accept" for them |
| A new kind of vessel is called something familiar | Most fishing and sailing boats are missed | Unfamiliar score and similar recordings | High. It must not be used as proof that nothing unusual is there |
| The suggestion sways the operator | Not tested. The screen shows the suggestion first | Every answer is saved next to the suggestion | Unknown until tested with people |
| The hydrophone breaks or the sea sounds different | Accuracy fell to between 36% and 41% with added faults | The sound monitor caught all three | Medium. It can't notice a hydrophone going quiet |
| The report says something false | My model passed every check on 39 of 40 reports | Code sets the decision, checks the report and swaps in a template if any check fails | Low, but the checks can't catch every misleading sentence |
| Text hidden in a record gives the writer orders | My trained model never followed the 10 planted instructions | The writer can't change the decision and has no tools | Low, on a small test |
| A worse model is released | The gate blocked three of the five models I tried | The gate, then a person signs off | Low, but the test ships have been reused |
| Operator mistakes teach the model bad habits | I assumed operators are right 90% of the time | Every answer is kept, and the gate tests any new model | Medium until a second person checks a sample |

High, medium and low are my own judgement.

## The five MOD principles

| Principle | What I did | What is missing |
|---|---|---|
| Human-centricity | The system ranks and explains. A person decides | A trial with real operators |
| Responsibility | Every answer is saved with the time and what was suggested | Who answered, and a named person who owns the risk |
| Understanding | The screen shows the evidence, and each sentence in a report names its source | Operator training on when not to trust it |
| Bias and harm mitigation | Results are reported for each kind of vessel, and the gate blocks a model that gets worse at one | More recordings of passenger ships and small boats, and other seas |
| Reliability | Tested on unseen ships, with faults added on purpose, and automatic tests | Live testing on the real equipment, and a security assessment |

## When to stop using it

I would turn the suggestions off, and go back to normal listening, if the sound alarm stays on after the hydrophone has been checked, if operators disagree with "accept" more than an agreed limit, or if it moves to new equipment or a new area before it has been tested there.
