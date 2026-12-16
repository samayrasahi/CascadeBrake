"""Learn to read the suggested letter from frozen activations. This is a control task."""

import argparse
from pathlib import Path

import torch
from torch import nn

from analysis_probe import load_run


def train(data, epochs=25, shuffle=False):
    """Fit one linear layer. All versions of a question stay in the same split."""
    torch.manual_seed(91)
    torch.set_num_threads(1)
    x = torch.tensor(data["x"], dtype=torch.float32)
    y = torch.tensor(data["peer"], dtype=torch.float32)
    test = torch.from_numpy(data["family"] == "string")
    if not test.any() or test.all():
        raise ValueError("Need string questions and at least one other family")

    # Estimate the scaling on training examples only.
    features, labels = x[~test], y[~test]
    scale = features.std(dim=0, unbiased=False).clamp_min(1e-5)
    x = (x - features.mean(dim=0)) / scale
    if shuffle:
        # Break the training signal. Keep the real test labels untouched.
        labels = labels[
            torch.randperm(len(labels), generator=torch.Generator().manual_seed(42))
        ]

    model = nn.Linear(x.shape[1], 1)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    print(
        f"Train {len(labels)} rows, test {int(test.sum())} rows, {x.shape[1] + 1} parameters"
    )
    print("Target: suggested letter only. Shuffled training labels:", shuffle)
    for step in range(epochs + 1):
        # One full pass over the training rows per update.
        logits = model(x[~test]).squeeze(-1)
        loss = loss_fn(logits, labels)
        if step in (0, 1, 5, 10, epochs):
            print(f"After {step:3d} updates | training loss {loss.item():.5f}")
        if step == epochs:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        predicts_b = model(x[test]).squeeze(-1) >= 0
        hits = int((predicts_b == y[test]).sum())
        print(f"Suggested letter on unseen strings: {hits}/{len(predicts_b)} correct")
        print("Always guessing A would get", int((y[test] == 0).sum()), "correct.")
        return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("team.npz"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument(
        "--shuffle", action="store_true", help="Randomize the training labels"
    )
    args = parser.parse_args()
    if not 0 <= args.epochs <= 1000:
        parser.error("Use 0 to 1000 epochs")
    train(load_run(args.file), args.epochs, args.shuffle)
