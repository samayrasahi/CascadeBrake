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
