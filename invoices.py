"""Replay two-model invoice mappings and a simulated supplier header correction."""

import argparse
from pathlib import Path

import numpy as np

from handoff import collect, load_traces

FIELDS = (
    "goods_total",
    "labor_fee",
    "freight_cost",
    "local_tax",
    "promo_discount",
    "prior_credit",
    "deposit_paid",
    "service_fee",
)
N_FILES = 16
STAGES = ("initial", "full", "selective")


def layout(i, corrected=False):
    """Eight balanced rotations per naming convention. A later notice swaps two labels."""
    names = list(FIELDS) if i < 8 else [f.replace("_", " ").title() for f in FIELDS]
    order = np.random.default_rng(420 + i // 8).permutation(8)
    header = [names[k] for k in np.roll(order, i % 8)]
    if corrected:
        header[0], header[1] = header[1], header[0]
    return names, header


def request_fields(i, stage):
    if stage == "direct":
        return []
    if stage not in STAGES:
        raise ValueError("Unknown invoice stage")
    names, header = layout(i, stage != "initial")
    old = layout(i)[1]
    return [
        k
        for k, field in enumerate(names)
        if stage != "selective" or old.index(field) != header.index(field)
    ]


def prompts(stage):
    if stage not in STAGES:
        raise ValueError("Unknown invoice stage")
    for i in range(N_FILES):
        names, header = layout(i, stage != "initial")
        for k in request_fields(i, stage):
            yield f"print({header!r}.index({names[k]!r}))"


def traces(stage, directory=Path(".")):
    return load_traces(
        directory / f"invoice-{stage}.npz",
        codes=prompts(stage),
        controls=stage == "initial",
    )


def record(stage, directory):
    path = directory / f"invoice-{stage}.npz"
    if path.exists():
        raise ValueError(f"Use a fresh directory, {path} already exists")
    collect(path, codes=prompts(stage), controls=stage == "initial")
    print(stage, "prompt tokens", traces(stage, directory)["tokens"].sum(0).tolist())


def invoice_workflow():
    from operator import add, sub

    from workflow import Task, Workflow

    def sum_three(a, b, c):
        return a + b + c

    return Workflow(
        FIELDS,
        {
            "subtotal": Task(("goods_total", "labor_fee"), add),
            "extras": Task(("freight_cost", "local_tax", "service_fee"), sum_three),
            "credits": Task(
                ("promo_discount", "prior_credit", "deposit_paid"), sum_three
            ),
            "gross": Task(("subtotal", "extras"), add),
            "due": Task(("gross", "credits"), sub),
        },
    )


def row(i):
    # Values are integer cents in physical column order. The notice only changes labels.
    return [str((j + 1) * 100 + 7 * i + j * j) for j in range(8)]


def expected(i, corrected):
    """Compute the expected report independently from the named invoice entries."""
    names, header = layout(i, corrected)
    values = dict(zip(header, map(int, row(i)), strict=True))
    goods, labor, freight, tax, promo, credit, deposit, service = [
        values[k] for k in names
    ]
    billed = goods + labor + freight + tax + service
    return {
        "subtotal": goods + labor,
        "extras": freight + tax + service,
        "credits": promo + credit + deposit,
        "gross": billed,
        "due": billed - promo - credit - deposit,
    }


def process(i, stage, prior, decisions, graph):
    from csv_guard import verified_totals

    corrected = stage != "initial"
    if corrected and prior is None:
        raise ValueError("Missing verified snapshot")
    names, header = layout(i, corrected)
    proposals = list(prior) if prior is not None else [None] * len(names)
    for k, choice in zip(request_fields(i, stage), decisions, strict=True):
        proposals[k] = int(choice)
    # Recheck cached decisions as well. Missing or duplicate headers always stop.
    amounts, verified = verified_totals(header, [row(i)], names, proposals, repair=True)
    inputs = {k: amounts[name] for k, name in zip(FIELDS, names, strict=True)}
    reference = expected(i, corrected)
    result, executed = graph.update(
        inputs,
        validate=lambda report: all(report[k] == v for k, v in reference.items()),
        full=stage == "full",
    )
    return (
        [d.column for d in verified],
        result,
        executed,
        sum(d.stopped for d in verified),
    )


def recover(directory=Path("."), show=None):
    data = {stage: traces(stage, directory) for stage in STAGES}
    choices = {s: d["review"].argmax(1).reshape(N_FILES, -1) for s, d in data.items()}
    if show is not None:
        if not 1 <= show <= N_FILES:
            raise ValueError("Unknown invoice")
        index = show - 1
        names, header = layout(index)
        print("Original header", header)
        print("Corrected header", layout(index, True)[1])
        print("Physical row in cents", row(index))
        original = data["initial"]
        for j, name in enumerate(names):
            r = index * len(names) + j
            print(
                f"{name}: proposed {original['planner'][r].argmax()}, "
                f"independent {original['solo'][r].argmax()}, "
                f"with peer {choices['initial'][index, j]}, verified {header.index(name)}"
            )
    costs = {s: int(d["tokens"][:, :2].sum()) for s, d in data.items()}
    print(
        "Initial planner and reviewer tokens",
        costs["initial"],
        "additional diagnostic tokens",
        int(data["initial"]["tokens"][:, 2].sum()),
    )
    results = {}
    for stage in ("full", "selective", "direct"):
        tasks = repairs = 0
        reports = []
        for i in range(N_FILES):
            graph = invoice_workflow()
            old, before, _, _ = process(
                i, "initial", None, choices["initial"][i], graph
            )
            updates = [] if stage == "direct" else choices[stage][i]
            _, after, executed, fixed = process(i, stage, old, updates, graph)
            tasks += len(executed)
            repairs += fixed
            reports.append(after)
            if show == i + 1:
                print(
                    stage,
                    "due in cents",
                    before["due"],
                    "->",
                    after["due"],
                    "reran",
                    executed,
                )
        if stage == "full":
            baseline = reports
        elif reports != baseline:
            raise ValueError("Recovery diverged from a full rebuild")
        results[stage] = {
            "reports": len(reports),
            "tasks": tasks,
            "corrected": repairs,
            "retry_tokens": costs.get(stage, 0),
            "total_tokens": costs["initial"] + costs.get(stage, 0),
        }
        print(stage, results[stage])
    return results


def restart(directory, show, path, resume):
    """Restart the two stages in separate processes with independently checked inputs."""
    i = show - 1
    graph = invoice_workflow()
    version = f"invoice-v1-{show}"
    if not resume:
        initial = traces("initial", directory)["review"].argmax(1).reshape(N_FILES, -1)
        _, before, _, _ = process(i, "initial", None, initial[i], graph)
        graph.checkpoint(path, version=version)
        print(f"Saved invoice {show}, due {before['due']} cents")
        return
    names, header = layout(i)
    old = [header.index(name) for name in names]
    physical = row(i)
    source = {key: int(physical[j]) for key, j in zip(FIELDS, old, strict=True)}
    trusted = {**source, **expected(i, False)}
    graph.restore(path, version=version, validate=lambda values: values == trusted)
    _, after, executed, _ = process(i, "direct", old, [], graph)
    print(f"Restored invoice {show}, due {after['due']} cents, reran {executed}")
    return after, executed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", choices=STAGES)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--resume", type=Path)
    parser.add_argument("--show", type=int, choices=range(1, N_FILES + 1))
    args = parser.parse_args()
    if args.checkpoint or args.resume:
        if args.show is None:
            parser.error("Choose an invoice with --show")
        restart(
            args.directory, args.show, args.checkpoint or args.resume, bool(args.resume)
        )
    elif args.collect:
        if args.show:
            parser.error("Replay separately with --show")
        record(args.collect, args.directory)
    else:
        recover(args.directory, args.show)


if __name__ == "__main__":
    main()
