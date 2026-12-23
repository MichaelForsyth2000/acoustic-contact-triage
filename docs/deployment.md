# How a company could deploy this

This is a design, not a deployed system. I built the parts marked **built** in this repo and tested them on public recordings. The parts marked **planned** are what I would do next with a real customer.

## The user and the problem

An operator listens to underwater sound for hours, with more contacts than time. The system suggests what each contact is, says how sure it is, and puts the ones it is most likely to have wrong at the top. The operator makes every decision.

In my simulation, an operator with time for 30% of contacts reached 46% of the system's mistakes by following the queue, against 30% when taking contacts as they came. That assumes the operator is right 90% of the time, which I haven't tested with real people.

## Where it would run

I assumed a ship that may have no internet for weeks, so nothing in daily use may depend on a cloud service.

| Part | On the ship | On shore |
|---|---|---|
| Sound measurements, models and queue | Runs here | Same version, for testing |
| Sound search | Holds an approved library of past recordings | Library is built and checked here |
| Report writer | My fine-tuned 0.6B model, or the template | Claude is an option where a connection is allowed |
| Training | Never | All training and testing |
| Operator answers | Saved here | Copied over when in port, then reviewed |

The small model takes about 3 seconds a report on a MacBook with an M4 chip. I haven't timed the full chain on ship hardware, so that is the first thing I would measure.

## How a contact moves through it

```mermaid
flowchart LR
    A[Hydrophone] --> B[Sound monitor]
    B --> C[Models: kind, confidence, unfamiliar score]
    C --> D[Queue: riskiest first]
    C --> E[Report writer]
    E --> F{Passes every check?}
    F -- yes --> G[Operator screen]
    F -- no --> H[Template report] --> G
    D --> G
    G --> I[Operator decides]
    I --> J[Saved answer]
```

**Built:** the models, queue, reports, checks, template swap and operator screen, all running on saved recordings. The sound monitor is built and tested separately.

**Planned:** a live hydrophone feed, and showing the monitor's alarm on the operator screen.

## How it gets better without getting worse

1. Operators answer the contacts that would teach the model most. In my test, 900 chosen answers taught the model about as much as 1,600 random ones.
2. On shore, a second person checks a sample of the answers. **Planned.**
3. A new model is trained and logged in MLflow. **Logging is built.**
4. The gate compares it with the current model on ships neither has heard. It must be clearly more accurate, no kind of vessel may get more than 3 points worse, and its confidence must stay honest. **Built.**
5. A person signs off the release. The ship checks its signature before installing it, and keeps the previous version so it can go back. **Planned.**

The gate has already done its job once. It blocked my most accurate model because its confidence was wrong by 9.1 points on average. After I corrected that, the error was 1.4 points and it was accepted.

One thing I would change: I have used the same test ships many times. A real release needs a final set of ships that nobody looks at until sign-off.

## What to watch once it is running

| Watch | Why | Status |
|---|---|---|
| How different the sound is from normal | Caught the hum, muffling and hiss I added on purpose. Accuracy fell from 62% to between 36% and 41% in those tests | Built |
| Loudness | The models ignore it, so the monitor can't tell when a hydrophone slowly goes quiet | Planned |
| How often operators disagree, by kind of vessel | The only direct sign of accuracy at sea | Answers are saved, summary is planned |
| How often a report is swapped for the template | A sudden rise means the writer has met something new | Counted when the reports are written, alert is planned |

An alarm means "check this", not "the model is wrong". Three of the four 2023 seasons set it off, but accuracy didn't fall in step with it. The season with the lowest accuracy, spring 2023, didn't set it off.

## If something breaks

| What fails | What the operator gets |
|---|---|
| The report writer | A template report with the same decision and evidence |
| The models, or a sound alarm | The contacts in time order, with a clear notice that suggestions are off (planned) |
| The connection to shore | No change, because nothing on the ship needs it |

## Security

- The recordings, operator answers and trained models would all be sensitive in real use. They stay on the customer's systems, and only approved releases go to the ship.
- The language model gets one contact's evidence and returns text. It has no tools, no network access and can't change the decision, because code sets that before the model runs.
- I planted false instructions in 10 test records. Neither Claude nor my trained model followed them.
- For the UK MOD, security would follow its [Secure by Design](https://www.digital.mod.uk/secure-by-design/what-is-sbd) approach from the start. I haven't done a security assessment.

## How I would roll it out

1. **Replay:** run it on the customer's own past recordings. The public data comes from two hydrophones at one Canadian observatory, so I expect the accuracy to change.
2. **Silent trial:** run it next to operators without showing them anything, and compare answers afterwards.
3. **Supervised use:** show the suggestions to a few trained operators. Half the time, ask for their answer first, to see if the suggestion is swaying them.
4. **Wider use:** only if the operators do better with it than without it.

The customer and I would agree the pass mark for each stage before it starts.
