"""Learn a reference distribution from activations alone, without correctness labels."""

import numpy as np


def unit_directions(x, center):
    centered = x - center
    length = np.linalg.norm(centered, axis=1, keepdims=True)
    return centered / np.maximum(length, 1e-12)


class Novelty:
    """Mean cosine distance to the five closest centered reference activations."""

    def __init__(self, reference, k=5):
        ref = np.asarray(reference, dtype=np.float64)
        if ref.ndim != 2 or not 1 <= k <= len(ref) or not np.isfinite(ref).all():
            raise ValueError(
                "Need a finite reference matrix and a valid neighbor count"
            )
        self.center = ref.mean(axis=0)
        self.reference = unit_directions(ref, self.center)
        self.k = k

    def score(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("Expected finite activations from the same layer")
        distances = 1 - unit_directions(x, self.center) @ self.reference.T
        closest = np.partition(distances, self.k - 1, axis=1)[:, : self.k]
        return closest.mean(axis=1)


def percentile(scores):
    """Midranks within a batch, with equal ranks for ties."""
    a = np.sort(scores)
    return (np.searchsorted(a, scores) + np.searchsorted(a, scores, side="right")) / (
        2 * len(a)
    )


def rank_methods(reference, x, logits):
    # Scores never use the key, solo control, answer menu or planner recommendation.
    unusual = Novelty(reference).score(x)
    top = np.sort(logits, axis=1)[:, -2:]
    uncertain = top[:, 0] - top[:, 1]
    return {
        "novelty": unusual,
        "confidence": uncertain,
        "combined": (percentile(unusual) + percentile(uncertain)) / 2,
    }


def review_weights(scores, budget):
    """Split tied positions fairly. Do not prefer earlier prompt rotations."""
    if not 0 < budget <= len(scores):
        raise ValueError("Invalid budget")
    cutoff = np.sort(scores)[-budget]
    higher = scores > cutoff
    tied = scores == cutoff
    return higher.astype(float) + tied * (budget - higher.sum()) / tied.sum()


def learn_cutoff(reference, groups, quantile=0.75):
    """Hold out whole groups to avoid measuring distance to a near-copy of oneself."""
    groups = np.asarray(groups)
    if groups.shape != (len(reference),) or not 0 < quantile < 1:
        raise ValueError("Invalid reference groups or quantile")
    scores = np.empty(len(reference))
    for group in np.unique(groups):
        mask = groups == group
        scores[mask] = Novelty(reference[~mask]).score(reference[mask])
    return float(np.quantile(scores, quantile))


def previous_runs():
    """Secondary replay on two earlier protocols, without fitting to their labels."""
    from digits import load_digits, outcomes
    from handoff import FIELDS, fixtures, load_traces

    warehouse = load_traces("handoffs.npz")
    truth = np.array(
        [raw.splitlines()[0].split(",").index(f) for raw in fixtures() for f in FIELDS]
    )
    digit = load_digits("digits-prefix.npz")
    n = len(digit["truth"])
    _, answer, _, harm, _ = outcomes(digit)
    for name, features, logits, is_test, bad, changed in [
        (
            "warehouse",
            warehouse["x"],
            warehouse["review"],
            np.arange(len(truth)) >= 48,
            warehouse["review"].argmax(1) != truth,
            (warehouse["solo"].argmax(1) == truth)
            & (warehouse["review"].argmax(1) != truth)
            & (warehouse["review"].argmax(1) == warehouse["planner"].argmax(1)),
        ),
        (
            "digits",
            digit["x"][n:],
            digit["logits"][n:],
            np.repeat(digit["block"] >= 4, 2),
            (answer != digit["truth"][:, None]).ravel(),
            np.column_stack((np.zeros(n, dtype=bool), harm)).ravel(),
        ),
    ]:
        scores = rank_methods(features[~is_test], features[is_test], logits[is_test])
        budget = int(is_test.sum() // 4)
        print(
            f"{name}: {is_test.sum()} decisions, {bad[is_test].sum()} errors, {changed[is_test].sum()} harmful switches. Review {budget}."
        )
        for method, score in scores.items():
            flags = review_weights(score, budget)
            print(
                f"{method}: {flags @ bad[is_test]:g} errors, including {flags @ changed[is_test]:g} harmful switches"
            )


if __name__ == "__main__":
    previous_runs()
