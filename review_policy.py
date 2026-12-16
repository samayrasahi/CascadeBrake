"""Fit a review rule on prior digit traces, without opening any warehouse results."""

from pathlib import Path

import numpy as np

from analysis_probe import read_arrays
from digits import WIDTH, load_digits, outcomes

HIDDEN = 32
BUDGET = 0.25


def margins(logits):
    """Difference between the two highest raw digit scores."""
    top = np.sort(logits, axis=-1)
    return top[..., -1] - top[..., -2]


def threshold(scores, labels):
    """Maximize detected events under the review budget, then minimize alerts."""
    budget = int(len(labels) * BUDGET)
    if not labels.any() or not budget:
        raise ValueError("Insufficient validation cases")
    candidates = []
    for t in np.unique(scores):
        alert = scores >= t
        if alert.sum() <= budget:
            candidates.append((int(labels[alert].sum()), -int(alert.sum()), float(t)))
    if not candidates or max(candidates)[0] == 0:
        return float("inf")
    return max(candidates)[2]


def hybrid(params, x, margin):
    z = (x - params["mean"]) / params["scale"]
    hidden = np.maximum(0, z @ params["weights"].T + params["bias"])
    # Separate confidence input avoids burying the scalar among 896 activations.
    gap = (margin - params["gap_mean"][0]) / params["gap_scale"][0]
    return hidden @ params["head"][:-1] + gap * params["head"][-1] + params["offset"][0]


def fit(data):
    import torch
    from torch import nn

    torch.manual_seed(184)
    torch.set_num_threads(1)
    n = len(data["truth"])
    _, _, agree, harm, _ = outcomes(data)
    train = agree & (data["block"][:, None] < 3)
    val = agree & (data["block"][:, None] == 3)
    y = np.column_stack((np.zeros(n, dtype=bool), harm))
    x = data["x"][n:].reshape(n, 2, WIDTH)
    gap = margins(data["logits"][n:].reshape(n, 2, 10))
    mean = x[train].mean(0)
    scale = x[train].std(0).clip(1e-5)
    gm = gap[train].mean()
    gs = gap[train].std().clip(1e-5)
    z = torch.from_numpy((x[train] - mean) / scale)
    g = torch.from_numpy(((gap[train] - gm) / gs).astype("f")).unsqueeze(1)
    target = torch.tensor(y[train], dtype=torch.float32)
    features = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.ReLU(), nn.Dropout(0.25))
    output = nn.Linear(HIDDEN + 1, 1)
    optimizer = torch.optim.AdamW(
        [*features.parameters(), *output.parameters()], lr=0.002, weight_decay=0.05
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - target).sum() / target.sum())
    for _ in range(40):
        score = output(torch.cat((features(z), g), dim=1)).squeeze(1)
        loss = loss_fn(score, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    params = {
        "mean": mean,
        "scale": scale,
        "gap_mean": np.array([gm]),
        "gap_scale": np.array([gs]),
        "weights": features[0].weight.detach().numpy(),
        "bias": features[0].bias.detach().numpy(),
        "head": output.weight.detach().numpy()[0],
        "offset": output.bias.detach().numpy(),
    }
    raw = hybrid(params, x, gap)
    print(f"Training: {y[train].sum()} events / {train.sum()} agreements")
    for name, scores in (("gap", -gap), ("hybrid", raw)):
        cutoff = threshold(scores[val], y[val])
        params[name + "_cutoff"] = np.array([cutoff])
        print(f"{name} threshold {cutoff:.6f} (higher scores trigger review)")
        for group, mask in (
            ("validation", val),
            ("digit test", agree & (data["block"][:, None] >= 4)),
        ):
            flagged = (scores >= cutoff) & mask
            print(
                f"  {group}: flagged {flagged.sum()}/{mask.sum()}, caught {y[flagged].sum()}/{y[mask].sum()}"
            )
    return params


def load_policy(path):
    shapes = {
        "mean": (WIDTH,),
        "scale": (WIDTH,),
        "weights": (HIDDEN, WIDTH),
        "bias": (HIDDEN,),
        "head": (HIDDEN + 1,),
        "offset": (1,),
        "gap_mean": (1,),
        "gap_scale": (1,),
        "gap_cutoff": (1,),
        "hybrid_cutoff": (1,),
    }
    params = read_arrays(
        path, fields=dict.fromkeys(shapes, "f"), matrices=("weights",), optional=()
    )
    for key, shape in shapes.items():
        value = params[key]
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid parameter: {key}")
    if (params["scale"] <= 0).any() or params["gap_scale"][0] <= 0:
        raise ValueError("Invalid feature scale")
    return params


def alerts(params, x, logits, planner):
    """Online inputs exclude the control and answer key. Only shared choices qualify."""
    agrees = logits.argmax(axis=-1) == planner
    gap = margins(logits)
    return {
        "gap": agrees & (-gap >= params["gap_cutoff"][0]),
        "hybrid": agrees & (hybrid(params, x, gap) >= params["hybrid_cutoff"][0]),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.save and (args.save.exists() or args.save.suffix != ".npz"):
        parser.error("Use a new .npz filename")
    fitted = fit(load_digits("digits-prefix.npz"))
    if args.save:
        with args.save.open("xb") as f:
            np.savez(f, **fitted)
        load_policy(args.save)
