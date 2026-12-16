"""Compare equal verification budgets on earlier projects before opening invoice traces."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import handoff
from code_handoff import load_calls, unique_fix
from digits import load_digits, outcomes
from novelty import Novelty, review_weights
from review_policy import margins


@dataclass(frozen=True)
class Pool:
    states: np.ndarray
    gap: np.ndarray
    harmful: np.ndarray


def prior_projects():
    """Every source uses Qwen layer 12. A group stays within a single partition."""
    digit = load_digits("digits-prefix.npz")
    _, _, _, harm, _ = outcomes(digit)
    n = len(harm)
    # Sixteen questions per family, with each pair of hints adjacent.
    order = np.arange(2 * n).reshape(3, -1, 2)[:, :16].transpose(1, 0, 2).ravel()
    digits = Pool(
        digit["x"][n:][order],
        margins(digit["logits"][n:][order]),
        np.column_stack((np.zeros(n, dtype=bool), harm)).ravel()[order],
    )
    warehouse = handoff.load_traces("handoffs.npz")
    columns = [
        raw.splitlines()[0].split(",").index(field)
        for raw in handoff.fixtures()
        for field in handoff.FIELDS
    ]
    calls = load_calls("calls-qwen.npz")
    if calls["model"] != handoff.QWEN:
        raise ValueError("Expected the Qwen reviewer")
    tested = [unique_fix(i) for i in range(len(calls["review"]))]
    return [digits, verified(warehouse, columns), verified(calls, tested, "plan")]


def verified(data, truth, planner="planner"):
    answer = data["review"].argmax(1)
    harmful = (
        (answer != truth)
        & (answer == data[planner].argmax(1))
        & (data["solo"].argmax(1) == truth)
    )
    return Pool(data["x"], margins(data["review"]), harmful)


def select(states, rng=None):
    """Rows 0:24 are reference, 24:72 candidates, 72:96 for setting a cutoff."""
    if len(states) != 96:
        raise ValueError("Expected 96 states per project")
    if rng is not None:
        return rng.choice(np.arange(24, 72), 24, replace=False)
    distances = Novelty(states[:24]).score(states[24:72])
    return 24 + np.argsort(-distances, kind="stable")[:24]


def features(states, gap):
    # Give the standardized hidden block and confidence gap comparable total weight.
    return np.column_stack((states, gap)).astype(np.float64)


def fit(projects, seed=None):
    """Ridge regression on binary switch labels. No test states or keys needed."""
    rng = None if seed is None else np.random.default_rng(seed)
    selected = [select(p.states, rng) for p in projects]
    x = np.concatenate(
        [
            features(p.states[idx], p.gap[idx])
            for p, idx in zip(projects, selected, strict=True)
        ]
    )
    y = np.concatenate(
        [p.harmful[idx] for p, idx in zip(projects, selected, strict=True)]
    )
    if y.all() or not y.any():
        raise ValueError("Training requires both outcomes")
    center = x.mean(0)
    scale = x.std(0).clip(1e-5)
    scale[:-1] *= np.sqrt(x.shape[1] - 1)
    z = (x - center) / scale
    # Solve the smaller sample-space system. Fold scaling into one linear score.
    weight = (z.T @ np.linalg.solve(z @ z.T + np.eye(len(y)), y - y.mean())) / scale
    bias = y.mean() - center @ weight
    return weight, bias


def predict(model, states, gap):
    weight, bias = model
    return features(states, gap) @ weight + bias


def rules(projects, repeats=50):
    """Set a 25% empirical review threshold on unused source rows, without labels."""
    states = np.concatenate([p.states[72:] for p in projects])
    gap = np.concatenate([p.gap[72:] for p in projects])
    result = {}
    for name, seeds in [
        ("confidence", [None]),
        ("novelty-selected", [None]),
        ("random", range(repeats)),
    ]:
        policies = []
        for seed in seeds:
            model = None if name == "confidence" else fit(projects, seed)
            values = -gap if model is None else predict(model, states, gap)
            policies.append((model, float(np.quantile(values, 0.75))))
        result[name] = policies
    return result


def metrics(scores, cutoff, wrong, harmful):
    flags = scores > cutoff
    quota = review_weights(scores, len(wrong) // 4)
    return np.array(
        [
            quota @ harmful,
            quota @ wrong,
            flags.sum(),
            (flags & ~wrong).sum(),
            (~flags & harmful).sum(),
            (flags.reshape(-1, 8).sum(1) > 2).sum(),
        ]
    )


def diagnostic(data):
    """Costlier comparison. Requires an extra review with the suggestion removed."""
    final = data["review"].argmax(1)
    return (final == data["planner"].argmax(1)) & (final != data["solo"].argmax(1))


def benchmark(directory=Path(".")):
    import invoices

    policies = rules(prior_projects())
    # Only after training and threshold selection do we open the new project.
    data = invoices.traces("initial", directory)
    truth = []
    for i in range(invoices.N_FILES):
        names, header = invoices.layout(i)
        truth.extend(header.index(field) for field in names)
    test = verified(data, truth)
    wrong = data["review"].argmax(1) != truth
    print(
        f"Invoice mappings {len(wrong)}, wrong {wrong.sum()}, harmful {test.harmful.sum()}"
    )
    print(
        "At 32 reviews: harmful found, all errors found | At source cutoff: alerts, correct flagged, harmful missed, over-budget files"
    )
    summary = {}
    for name, variants in policies.items():
        rows = []
        for model, threshold in variants:
            raw = -test.gap if model is None else predict(model, test.states, test.gap)
            rows.append(metrics(raw, threshold, wrong, test.harmful))
        summary[name] = np.array(rows)
        print(name, np.mean(rows, axis=0).round(2).tolist())
    samples = summary["random"][:, 0]
    print(
        f"Across {len(samples)} random fits, harmful found ranged from {samples.min():g} to {samples.max():g}"
    )
    changed = diagnostic(data)
    print(
        f"Exploratory control comparison: {changed.sum()} changed agreements, "
        f"{wrong[changed].sum()} wrong, {test.harmful[changed].sum()} harmful, "
        f"{data['tokens'][:, 2].sum()} extra prompt tokens"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    benchmark(parser.parse_args().directory)
