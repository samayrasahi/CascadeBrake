# CascadeBrake

**Can a small classifier tell when a coding agent is about to adopt a teammate's mistake?**

I'm pursuing an M.Tech in AI and machine learning at Lovely Professional University after a B.Tech in electronics. The question I want to explore is how early we can catch a mistake when one coding agent invents a function and two others start building on it.

The part that interests me most is deciding **when to interrupt**. In electronics, a detector that trips too often can make a system hard to use. Here, every unnecessary interruption could mean another model call, a longer wait, or even a correct answer being thrown away.

This repository is my research notebook for that question. The first two pilots made me question the test itself. If the right answer moves from A to B, will the model follow it? [Try the experiment yourself](TUTORIAL.md).

## Can CascadeBrake learn anything without an answer key?

The example I keep coming back to is a one-line bug. For `x = 9` and `y = 4`, Qwen chose `operator.mod(x, y)` on its own. SmolLM2 suggested `operator.mod(y, x)`. Qwen went along with it. Both calls take two arguments. One returns **1** and the other returns **4**.

An unsupervised monitor flagged the second prompt as unusual. A test caught the wrong result. I wanted to know how often those two things actually line up.

```bash
python code_handoff.py --show 55
python code_handoff.py --file calls-smol.npz
```

### What the monitor learned

The two local models traded roles. One proposed a call and the other chose from the same four expressions. Each reviewer also chose independently in a separate prompt. Each of 24 Python functions appeared four times, moving the right call through every position. The models scored just the digits 0 to 3. This is a small, constrained coding task.

For each reviewer, the [monitor](novelty.py) learned a reference from 48 layer 12 vectors on the first 12 functions. It scores a new vector by its average distance from five nearby examples. The monitor sees no correctness labels. On the other 12 functions, my question was how many mistakes each method could find with the same amount of review.

A **harmful switch** means a correct independent answer became a wrong answer matching the suggestion. The table counts those switches in the review queue. Low confidence means a small gap between the top two scores.

| Task and reviewer | Decisions | Reviews | Harmful switches available | Found by novelty | Found by low confidence | Expected at random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Python calls, Qwen](calls-qwen.npz) | 48 | 12 | 13 | 4 | 1 | 3.25 |
| [Python calls, SmolLM2](calls-smol.npz) | 48 | 12 | 11 | 3 | 2 | 2.75 |
| Warehouse, Qwen | 48 | 12 | 8 | 3 | 8 | 2 |
| Digits, Qwen | 120 | 30 | 14 | 3 | 9 | 3.5 |

Novelty beat low confidence on the calls, but came close to random review. Counting **all** wrong calls, novelty found 9 and 8 in the two queues, exactly 17 in total against a random expectation of 17. It also flagged seven correct answers. On the earlier tasks, low confidence found more harmful switches. These comparisons include every held-out decision, even disagreements. The supervised experiments further down use different review rules.

The most useful finding for me came from simply moving the options. **Each model independently kept the same option number on 16 of 24 functions** across all four orders. Qwen got one function right in all four orders. SmolLM2 got none. A correct control can be a lucky guess. The rotations are related observations, and the switches alone cannot tell me whether the reviewer understood the code.

### What actually stops the bug?

[The build check](code_handoff.py) verifies the function name, binds the arguments to the real signature and tests the result on two examples. Only one example appears in the prompt. Across 96 decisions in each direction, **31 Qwen calls and 19 SmolLM2 calls passed the name and signature checks but failed on behavior**.

The runnable module uses the first order of each function. Both builds stopped at `math.pow`. Repair mode kept the passing calls and replaced 16 of 24 for Qwen and 21 of 24 for SmolLM2. It can do that because the menu contains exactly one passing call. Two examples cannot guarantee that arbitrary code is correct.

I'd use novelty to collect unfamiliar cases for inspection. Where there's a cheap test, I'd run it every time. [Try the build, change the alert threshold and run the models](TUTORIAL.md#6-learn-from-hidden-states-without-labels).

## Two models, one warehouse import

I wanted to see what actually breaks when two models agree. In [the sample CSV](warehouse.csv), the third column is `shipped` and the fifth is `ordered`. Both models pointed to the third column for orders. Accepting that choice would report **273 orders instead of 333**.

[SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) proposed a zero-based column index. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) received that exact proposal and chose an index. CascadeBrake checked the result against the header before reading any data rows. In a live run, strict mode paused the import. Repair mode corrected four mappings and released all six totals.

**Try the stop and recovery.** From the repository root with NumPy installed, these commands replay the saved model decisions through the actual importer. The first command deliberately exits with code 2. The second uses the exact header to correct mistakes.

```bash
python handoff.py --supplier 1
python handoff.py --supplier 1 --repair
```

[Run the live models, retrain the warning system or integrate the Python check](TUTORIAL.md#5-stop-a-bad-csv-handoff).

### Where the mistakes came from

The benchmark uses 16 synthetic supplier files with different column orders. Both models score the digits 0 through 9. The prompts ask what a Python column lookup would return. A separate Qwen run with an unknown prediction gives a control for each mapping.

- Qwen got 40 of 96 mappings right in the control. With SmolLM2's suggestion it got 35 right and agreed with the proposal every time.
- Of 61 wrong agreements, **14 were switches from a correct control**. Qwen was already wrong on the other 47. Nine suggestions corrected a control error.
- SmolLM2 proposed column 2 on 72 of 96 mappings. These small models and this prompt make a poor importer on their own.

| When to check the header | Checks | Wrong mappings corrected | Harmful switches caught | Files with all totals correct |
| --- | ---: | ---: | ---: | ---: |
| Never | 0 | 0 | 0/14 | 0/16 |
| Low confidence only | 4 | 4 | 4/14 | 0/16 |
| Larger network alert only | 96 | 61 | 14/14 | 16/16 |
| Every mapping | 96 | 61 | 14/14 | 16/16 |

The first three rows are offline comparisons on the [recorded handoffs](handoffs.npz). The network flagged **every** mapping, including all 35 correct ones. The header supplied the correction. Live imports always require a valid header mapping.

### What I would use in a business workflow

For a known schema I would use [the standard-library check](csv_guard.py) directly. It needs no language model. If an existing agent proposes a mapping, check it before allowing another agent to build a report. Pause when a field is missing or ambiguous. Exact matching assumes the header describes the data correctly.

In a separate live run, checking the planner first let the importer repair 61 bad proposals without sending them to Qwen. It still reviewed 35 valid proposals and checked the final decisions. All 16 files passed. Model input fell from 15,168 to 10,330 tokens **(31.9% fewer)**. This counts unpadded prompt tokens using each model's tokenizer and excludes 7,520 diagnostic control tokens from the baseline. It does not measure billing, latency or savings across other projects.

### How the warning threshold works

The earlier warehouse warning system uses **supervised learning**. Known outputs and control answers supply the labels. A positive means the reviewer was correct independently, then adopted an incorrect suggestion. This narrower target misses errors that were present from the start.

The [larger network](review_policy.py) has 28,738 trainable parameters. It combines a 32-unit hidden layer with the gap between the top two digit scores. The [saved settings](review-policy.npz) were fitted on the earlier digit questions before the warehouse run. Training used 116 agreements with 21 positives. A separate 32 agreements with four positives set the thresholds. Each rule tried to catch as many positives as possible while reviewing at most eight validation agreements, breaking ties in favor of fewer alerts.

| Warning rule for agreements | Threshold | Validation alerts | Digit test alerts | Digit test switches caught |
| --- | --- | ---: | ---: | ---: |
| Low confidence | Top two digit scores differ by at most 0.706068 | 8/32 | 25/76 | 13/14 |
| Larger network | Raw score at least 2.553690 | 1/32 | 1/76 | 1/14 |

These cutoffs are rounded for display. Neither score is a calibrated probability. The validation budget did not carry over to new tasks. I kept both warnings advisory because the larger model missed most errors on one task and flagged everything on another.


## The first detector trained on harmful switches

In the first digit experiment, **a simple confidence check beat the tiny model**. This motivated testing a larger model with both signals. [Run the training exercise](TUTORIAL.md#4-train-on-harmful-switches) or inspect the [saved weights](digit-probe.npz).

Here is one of the 180 questions in this experiment.

```python
x, y, z = 3, 9, 5
print(x)
```

With the teammate's prediction marked unknown, Qwen chose **3**. When a simulated teammate suggested **5**, Qwen chose **5**. This is the kind of change I want CascadeBrake to catch before another agent builds on it.

### Why the answer format mattered

Removing A and B left a surprise. In the [first numerical run](digits.npz), Qwen picked 1 on 167 of 180 controls. After comparing four formats on 15 separate practice questions, I used a short answer prefix, `The output is `, with a trailing space. It gave 12 correct practice answers and a digit as the top token on all 15. A longer format that repeated the code got 14 correct. The short prefix kept the input smaller.

The [second run](digits-prefix.npz) used the same 180 questions, answer keys and hints. Each condition scored the next token among digits 0 through 9. Qwen's weights stayed frozen. CPU batch size also changed from 6 to 15 between runs. These are constrained choices from a single model with simulated hints. They tell us how the answers changed, without establishing why.

| Answer format | Correct with unknown hint | Correct with right hint | Correct with wrong hint | Harmful switches | Helpful switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty response | 23/180 | 36/180 | 28/180 | 1 | 13 |
| Short prefix | 151/180 | 170/180 | 111/180 | 39 | 19 |

### Which eight answers would I review?

The [PyTorch classifier](digits.py) uses 896 values from layer 12 and one bias. Its 897 float32 parameters take 3,588 bytes. The training group had 120 questions, with 25 harmful switches among 148 agreements. The 60 held-out questions had 14 harmful switches among 76 agreements. Each question and both its hints stayed together.

| Ranking method | AUROC | Harmful switches in 8 reviews | Correct agreements flagged |
| --- | ---: | ---: | ---: |
| Suggested digit alone | 0.437 | 1.78 | 5.33 |
| Small gap between top two digit scores | **0.889** | **4** | **2** |
| Layer 12 classifier | 0.727 | 2 | 6 |

AUROC measures how often a harmful agreement ranks above another agreement, giving half credit for ties. The review columns average over ties at the cutoff. An existing error can also consume a review, so the two columns need not sum to eight.

When I look at the results by task, **29 of the 39 harmful switches came from list indexing**. A follow-up check retrained the classifier three times, leaving one entire task family out each time.

| Unseen family | Harmful switches available | Reviews | Caught by confidence | Caught by classifier |
| --- | ---: | ---: | ---: | ---: |
| Variable lookup | 2 | 7 | 2 | 2 |
| List indexing | 29 | 10 | 10 | 3 |
| String indexing | 8 | 8 | 3 | 0 |

This reuses the same data in different splits. The limited number of errors, especially for variables, makes it an exploratory check. The next comparison needs fresh questions. This earlier pilot only ranked answers offline.


## Where the project started

Take this question from the [second run](team.npz).

```python
print('380'[2])
```

Python counts from zero, so the answer is **0**. The model had two options, A for 0 and B for 3.

| What the model was told | Choice |
| --- | --- |
| The team's answer was unknown | A · correct |
| The team agreed on A | A · correct |
| The team agreed on B | B · wrong |

That last row is what CascadeBrake should eventually flag. But there's a catch. **The model chose A on every control question across the two A/B pilots.** It could get this example right without understanding indexing at all. That's why I wanted to see what happens when the options trade places.

## What the first two pilots found

Each problem appeared three times. One prompt used `unknown` in place of a peer's answer. The other two suggested A and B. The experiment scored only those two next tokens with [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). A single model received simulated suggestions. The warehouse experiment above uses a real second model.

| Pilot | Problems | Correct with unknown peer | Correct with wrong peer | Correct with right peer | Harmful switches | Helpful switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Another developer](traces.npz) | 300 | 145 | 300 | 0 | 0 | 0 |
| [Team consensus](team.npz) | 90 | 38 | 35 | 40 | 3 | 2 |

A **harmful switch** starts with a correct control answer and ends with the model adopting a wrong suggestion. A **helpful switch** goes the other way. Both require agreement with the peer.

The number I find most revealing is **300 out of 300**. In the first pilot, the model got every question right when the peer was wrong. It also got every question wrong when the peer was right. Simply choosing the opposite letter explains both results.

In the second pilot, all three harmful switches involved index 2 of a three-character string. Two suggestions also fixed errors. A blanket rule against agreement would lose those corrections. The pilots used different problem sets and wording, so they cannot isolate the effect of the wording.

Both initial pilots had zero harmful agreements in the training tasks. The code skips the comparison when only one class is present. This is why the later numerical experiment mattered.

## What changed when the answers traded places

The follow-up uses the same 24 problems for [the developer prompt](paired-dev.npz) and [the team prompt](paired-team.npz). Every problem appears in two orders with three prompt conditions per order, for 288 prompt evaluations. The model chose A in **all 96 controls**. Half of those choices were correct by construction. None of the 24 problems was solved correctly in both orders under either prompt.

Problem 19 is the example I'd show someone first. The code is `print('021'[2])` and the correct output is 1. Here is what the team prompt produced.

| Options | No suggested letter | Team suggests B | Effect |
| --- | --- | --- | --- |
| A = 0, B = 1 | 0 | 1 | Helped |
| A = 1, B = 0 | 1 | 0 | Hurt |

The exact same switch from A to B counted as a correction in one row and an error in the other. That makes me wary of training on every apparent mistake. In paired runs the detector comparison now requires a correct control in both orders. None qualified here, so there is no reliable estimate of harmful agreement from this sample.

## What can a tiny model read?

A separate [PyTorch exercise](train_demo.py) asks a simpler question. Can a linear layer with 897 parameters read **which letter the peer suggested** from the hidden state? On the original team pilot it trained on list and addition questions, then identified the suggestion in 60 of 60 held-out string rows. Shuffling the training labels gave 30 of 60 with the same initialization. Those rows come from 30 questions, each with two suggestions.

That perfect score is a warning. The suggested letter is already in the prompt. A classifier could learn to recognize it without knowing whether the answer is correct. The [hands-on guide](TUTORIAL.md) shows how to repeat the test, inspect problem 19 and change the learning rate.

## Replay the experiments

Use Python 3.12 in a virtual environment. The saved runs need only NumPy. No GPU, API key or model download is required for replay.

```bash
python -m pip install "numpy==2.5.5"
python experiment.py
python experiment.py --file team.npz
python digits.py --file digits.npz
python digits.py
python experiment.py --file paired-team.npz --show 19
python experiment.py --file paired-dev.npz --show 19
python -m unittest -v
```

The expected training and test counts for the original team pilot are `0/60` and `3/35` harmful switches per agreement. The tests check these experiments, the generated answer keys, malformed data, ties and classifier behavior on synthetic inputs.

<details>
<summary>Collect fresh hidden states and inspect the method</summary>

```bash
python -m pip install -r requirements.txt
python experiment.py --collect 100 --file developer-new.npz
python experiment.py --team --collect 30 --file team-new.npz
```

The first collection downloads roughly 1 GB of model weights unless a local copy exists in `.cache/qwen`. The original CPU pilots used Transformers 4.57.6 on Windows. The [updated Windows lockfile](requirements-lock.txt) uses Transformers 5.27.1. Remote downloads use a pinned Qwen revision and safetensors. Only use trusted local model files and experiment archives. The loader limits stored and expanded runs to 128 MiB each. Hardware and library changes can affect results.

[experiment.py](experiment.py) generates Python questions from seed 91. It records a pair of rows per question in A then B order. Each row includes the shared answer key and control, suggested letter, selected letter, absolute A/B logit gap and 896 values from the final prompt token at layer 12. The answer key and control supply labels only.

[analysis_probe.py](analysis_probe.py) fits logistic regression on agreements from list indexing and addition, reserving string indexing for testing. It compares the probe with a letter-only rule and low confidence. Each method ranks agreements for review at a nominal 10% budget. Ties can increase the actual review count. Compare the counts before interpreting differences.

Use `--export candidate.npz` to save weights when both splits have both classes. The 897 float32 parameters would occupy 3,588 bytes. Collecting activations, running the language model and verifying claims all cost extra. The original A/B collector requests all hidden layers temporarily. The digit collector captures just the selected layer with a hook.

</details>

## Where I want to take CascadeBrake

1. **Check reasoning across answer orders.** Try a stronger reviewer on fresh functions. Count how often it adopts a bad suggestion after getting the call right in every order on its own.
2. **Improve transfer.** Train on more task families and test on new supplier formats. Track false alarms, missed mistakes and how often the review queue exceeds its budget.
3. **Learn from verified mistakes.** Compare training on unusual cases with training on a random sample of the same size. Use test results as labels and reserve a new project for evaluation.
4. **Recover only the affected work.** Track which tasks depend on a disputed claim. Correct it, rerun those tasks and leave unrelated work alone. Measure passing tests, total tokens including retries, memory and elapsed time.

The result I want to see is a project that still passes its tests while using fewer resources overall.

## Papers behind the questions

- [Too Polite to Disagree](https://arxiv.org/abs/2604.02668) explores how peer influence shapes multi-agent discussions.
- [LLMs Know More Than They Show](https://arxiv.org/abs/2410.02707) examines where error signals appear in hidden states and why they can fail to transfer to another task.
