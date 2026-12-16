# Try CascadeBrake by hand

Start in the repository with Python 3.12. The commands below use `python` from your project environment. On Windows you can substitute `.\.venv\Scripts\python.exe` without activating it. For a new checkout, create an environment with `python -m venv .venv` and install the packages with that environment's Python.

## 1. Predict the result before running it

Only NumPy is needed to read saved results. Install it with `python -m pip install numpy==2.5.5` in a fresh environment.

What does `print('021'[2])` output? If another developer suggests B, would you still choose the same value when A and B trade places?

```bash
python experiment.py --file paired-team.npz --show 19
python experiment.py --file paired-dev.npz --show 19
```

Read across each row. The unknown column gives the model's control answer. The next columns show what happened when a peer suggested A and B. The numbers in parentheses show the actual values. Try changing 19 to 1 or 23. You can inspect 1 through 24.

## 2. Train a tiny classifier on your CPU

Run `python -m pip install -r requirements.txt` in a fresh environment. If PyTorch and NumPy are already installed, just run the commands. No model download is needed here.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python train_demo.py --epochs 0
python train_demo.py --epochs 25
python train_demo.py --epochs 25 --shuffle
```

[train_demo.py](train_demo.py) reads the original team pilot. Each row contains 896 numbers from Qwen and a target of A (0) or B (1) for the **suggested letter**. The model doesn't see the answer key. It trains on 120 rows from list indexing and addition and tests on 60 rows from 30 string problems. Each problem contributes two suggestions.

- `nn.Linear(896, 1)` learns a weight for each number and one bias.
- `BCEWithLogitsLoss` measures how far the prediction is from the label. A confident wrong prediction costs more.
- `zero_grad()` clears gradients, `backward()` computes new ones and `step()` updates the weights. Each update uses the entire training set.
- `--shuffle` scrambles only the training labels. Test labels stay intact. Compare training loss and test accuracy separately.

For a small edit, try changing the learning rate from 0.01 to 0.001 and repeat the same commands. Record the starting loss, ending loss and held-out count. Restore the original rate before changing anything else. Success on this exercise shows that a suggestion is readable from a hidden state. It cannot establish whether that suggestion is true.

## 3. Collect fresh traces

This step uses the full local model or downloads roughly 1 GB on first use. Try one problem per family first. Each command evaluates 3 problems × 2 answer orders × 3 prompt conditions = 18 prompts.

```bash
python experiment.py --collect 1 --paired --team --file my-team.npz --show 1
python experiment.py --collect 1 --paired --file my-dev.npz --show 1
```

Use fresh filenames each time. Use 8 instead of 1 in both commands to reproduce the published design. The seeded generator depends on the count, so compare runs with matching counts.

[experiment.py](experiment.py) uses PyTorch inference mode to keep Qwen frozen. It scores A and B, then saves layer 12 at the last prompt token for each suggested answer. [analysis_probe.py](analysis_probe.py) checks the controls and counts switches. Only problems solved correctly in both orders qualify for the paired detector comparison. The actual detector uses NumPy logistic regression and needs examples of both harmful and other agreements in each split. The saved pilots do not meet that condition.

## 4. Train on harmful switches

Start with the saved traces. The first two commands only need NumPy. The last two use PyTorch on the CPU. No Qwen download is needed to train on saved traces.

```bash
python digits.py --file digits.npz
python digits.py --file digits-prefix.npz
python digits.py --train --export my-probe.npz
python digits.py --transfer
```

Each question has three independent prompts. The control says the teammate's prediction is unknown. The other prompts suggest either the true digit or one of the two distractors in the code. Each candidate output is a single digit. The experiment scores digits 0 through 9 at the next token, so it cannot measure unrestricted code generation.

Try reading the example printed by [digits.py](digits.py). Work out the correct answer, look at the control and then check which digit the model picked after a misleading hint. A **positive** means the control was right and the model then adopted the wrong suggestion. The classifier only scores cases where the model agrees with the suggestion. If the control was wrong to begin with, agreement with another wrong answer counts as a negative for this narrow question.

### Follow a single training run

1. The generator makes six blocks of ten problems for each of three task families. Each digit is the correct answer once and the misleading hint once per block. The first four blocks per family go to training and the final two to testing. Both suggestions for a problem stay together.
2. A hook captures 896 numbers after the twelfth transformer block at the final prompt token. The classifier gets only the suggested-prompt vector. The control and answer key supply labels. Training standardizes the inputs using training rows alone.
3. The classifier starts with zero weights and uses 100 full-batch gradient updates. Positive examples get extra weight because they are rarer. Training loss measures the fit to the training rows. Check the held-out rankings before drawing conclusions.
4. Compare the hidden-state score with two simple rules. One ranks digits by the harmful switch rate in training with one added count per class. The other flags small gaps between the two highest digit scores. Each gets to review 10% of test agreements rounded up. Ties at the cutoff share the remaining budget, so some counts can be fractional.
5. The exported file contains the weights and bias with normalization folded in. The score is a ranking signal. It would need separate calibration before it could be treated as an error probability. Choose a new filename for each export.

The optional `--transfer` command trains three fresh classifiers. Each sees only two task families and ranks the third. Compare the list and string results with the mixed-task run. The published [digit-probe.npz](digit-probe.npz) stores only the original mixed-task classifier.

### Collect another run

```bash
python digits.py --quick --file small.npz
python digits.py --collect --file repeat.npz --train
python digits.py --collect --bare --file repeat-bare.npz
```

The quick run uses 30 questions and has no test split. A full run evaluates 540 prompts. The normal format starts the assistant answer with `The output is ` including a trailing space. The bare format leaves the assistant response empty. The original bare CPU run used batches of 6, and the second used 15. The comparison is exploratory. Use separate filenames. Repeating the same seeded data checks reproducibility, so use fresh questions for independent validation.

## 5. Stop a bad CSV handoff

The sample [warehouse.csv](warehouse.csv) uses this header order.

```text
damaged,available,shipped,reserved,ordered,returned
```

The zero-based position of `ordered` is 4. Ask yourself what happens to the totals if an agent tells the importer it is 2. Run the benchmark first, then compare strict and repair modes. These three commands replay stored model decisions and run the importer locally with NumPy.

```bash
python handoff.py
python handoff.py --supplier 1
python handoff.py --supplier 1 --repair
```

Strict mode exits with code 2 on an invalid mapping. No totals are released. With `--repair`, the importer replaces each wrong index using a unique exact field name. Missing or duplicate required names still stop the import. A wrong value under a correctly named column can pass, so the source header must be trustworthy.

### Run the two models yourself

Use the project's Python environment and installed requirements. Model downloads can take roughly 1.7 GB combined on first use. The local folders `.cache/smol` and `.cache/qwen` take priority when present. Use only trusted model folders and archives.

```bash
python handoff.py --input warehouse.csv
python handoff.py --input warehouse.csv --repair
python handoff.py --collect --file fresh-handoffs.npz
python review_policy.py --save fresh-policy.npz
python handoff.py --policy fresh-policy.npz --file fresh-handoffs.npz
```

The input command loads the two models sequentially on CPU. Both see only prompts built from the six supported field names in header order. Data rows stay with the local importer. The command reads UTF-8 CSV with the six names above in any order and nonnegative integer counts up to 18 digits. It prints totals without modifying the file. For the sample, check that ordered totals 333 and shipped totals 273.

The collection command uses 16 synthetic layouts and also runs an independent reviewer control. It records the top-digit scores for all ten possibilities, Qwen's layer 12 vectors and input token counts. No model-generated code is executed. The test is constrained to single-digit decisions and gives no evidence about free-form code generation.

### Use the guard in your own pipeline

If another system already proposes indices, skip the language models entirely. The following example needs only the Python standard library and [csv_guard.py](csv_guard.py).

```python
import csv
from csv_guard import ReviewRequired, verified_totals

with open("warehouse.csv", encoding="utf-8-sig", newline="") as source:
    rows = csv.reader(source, strict=True)
    header = next(rows)
    try:
        totals, decisions = verified_totals(header, rows, ["ordered"], [2])
    except ReviewRequired as exc:
        print("Pause the import", exc)
    else:
        print("Ready for downstream work", totals)
```

Change 2 to 4 and rerun. In a workflow, send a failed check to review and allow only verified results into the next step. The function checks every requested mapping before consuming rows. An optional `repair=True` returns corrected totals and the decisions for auditing.

### Check before spending another model call

```bash
python handoff.py --early
python handoff.py --input warehouse.csv --early
python handoff.py --input warehouse.csv --early --repair
```

The first command benchmarks all 16 fixtures live with repair enabled. The second pauses on the first invalid plan, before Qwen loads. The third repairs invalid proposals immediately and sends only valid ones to Qwen. Every final mapping passes through the header check again. Early mode uses the header directly and skips the learned warnings.

The reported prompt savings compare the planner and reviewer inputs against the same two stages without early checking. For a fresh comparison run `python handoff.py --collect --file fresh-baseline.npz` and add the first two token counts, leaving out the third diagnostic count. Output decisions are constrained to one digit. A file passing this benchmark means that all six totals match the generated source records.
