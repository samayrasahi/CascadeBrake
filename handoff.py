"""Run two distinct local models on the same warehouse importer, or replay saved traces."""

import argparse
import csv
import io
import itertools
from pathlib import Path

import numpy as np

from digits import LAYER, WIDTH, prompt
from experiment import MODEL

FIELDS = ("ordered", "shipped", "returned", "damaged", "reserved", "available")
N_FILES = 16
SMOL = "HuggingFaceTB/SmolLM2-360M-Instruct"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"


def fixtures():
    """Fixed synthetic supplier exports, all with different field orders."""
    layouts = list(itertools.permutations(FIELDS))
    rng = np.random.default_rng(154)
    for i, index in enumerate(rng.choice(len(layouts), N_FILES, replace=False)):
        header = layouts[index]
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(header)
        for r in range(3):
            values = dict(
                zip(FIELDS, (110 + i + r, 90 + i + r, 10 + r, 1 + r, 20 + i, 55 + r))
            )
            writer.writerow([values[key] for key in header])
        yield buf.getvalue()


def header_tasks(header):
    for field in FIELDS:
        yield f"print({header!r}.index({field!r}))"


def tasks():
    for raw in fixtures():
        header = next(csv.reader(io.StringIO(raw)))
        yield from header_tasks(header)


def infer(texts, planner, *, capture_layer=None, prefix="The output is "):
    """Use SmolLM2 if planner is true, otherwise Qwen. Default to the CSV protocol."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(min(6, torch.get_num_threads()))
    if planner:
        name = ".cache/smol" if Path(".cache/smol/config.json").exists() else SMOL
        tokenizer = AutoTokenizer.from_pretrained(
            name,
            revision="a10cc1512eabd3dde888204e902eca88bddb4951",
            trust_remote_code=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            name,
            revision="a10cc1512eabd3dde888204e902eca88bddb4951",
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
        ).eval()
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL,
            revision="7ae557604adf67be50417f59c2c2f167def9a775",
            trust_remote_code=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision="7ae557604adf67be50417f59c2c2f167def9a775",
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
        ).eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    if any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != 10:
        raise ValueError("Expected ten single-token digits")
    head = model.lm_head.weight.detach()[[row[0] for row in ids]]
    if capture_layer is None:
        capture_layer = not planner
    scores = []
    hidden = []
    lengths = []
    with torch.inference_mode():
        for start in range(0, len(texts), 12):
            batch = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                + prefix
                for q in texts[start : start + 12]
            ]
            inputs = tokenizer(
                batch, padding=True, add_special_tokens=False, return_tensors="pt"
            )
            mask = inputs.attention_mask
            lengths.extend(mask.sum(1).tolist())
            pos = (mask * torch.arange(mask.shape[1])).amax(1)
            idx = torch.arange(len(batch))

            def capture(module, args, out, idx=idx, pos=pos):
                values = out[0] if isinstance(out, tuple) else out
                hidden.extend(values[idx, pos].numpy().copy())

            hook = (
                None
                if not capture_layer
                else model.model.layers[LAYER - 1].register_forward_hook(capture)
            )
            try:
                out = model.model(**inputs, use_cache=False)
            finally:
                if hook is not None:
                    hook.remove()
            scores.extend((out.last_hidden_state[idx, pos] @ head.T).numpy())
            if len(scores) % 48 == 0:
                print(
                    "SmolLM2" if planner else "Qwen",
                    len(scores),
                    "/",
                    len(texts),
                    flush=True,
                )
    return np.array(scores), np.array(hidden), np.array(lengths)


def propose(codes):
    import gc

    plans, _, p_tokens = infer(
        [
            f"What does this Python code print?\n{c}\nReply with the output digit only."
            for c in codes
        ],
        True,
    )
    gc.collect()
    return plans, p_tokens


def model_pair(codes, controls=True):
    plans, p_tokens = propose(codes)
    hints = plans.argmax(axis=1)
    # The reviewer receives the actual planner decision, never a manufactured hint.
    reviews = [prompt(c, int(h)) for c, h in zip(codes, hints)]
    independent = [prompt(c, "unknown") for c in codes] if controls else []
    scores, x, r_tokens = infer(reviews + independent, False)
    return plans, scores, x, p_tokens, r_tokens


def early_import(headers, readers, repair):
    """Intercept invalid plans before Qwen. Every final choice still gets checked."""
    from csv_guard import check_column, verified_totals

    codes = [code for header in headers for code in header_tasks(header)]
    plans, cost = propose(codes)
    proposed = plans.argmax(1).tolist()
    chosen = []
    pending = []
    for i, p in enumerate(proposed):
        file_index, which = divmod(i, len(FIELDS))
        decision = check_column(headers[file_index], FIELDS[which], p, repair=repair)
        chosen.append(decision.column)
        if not decision.stopped:
            pending.append(i)
        elif len(headers) == 1:
            print(f"Stopped {FIELDS[which]} before review: {p} -> {decision.column}")
    reviewer_tokens = 0
    if pending:
        batch = [prompt(codes[i], proposed[i]) for i in pending]
        scores, _, lengths = infer(batch, False)
        reviewer_tokens = int(lengths.sum())
        for i, choice in zip(pending, scores.argmax(1).tolist(), strict=True):
            chosen[i] = choice
    print(
        f"Planner prompts {len(codes)} ({cost.sum()} tokens), reviewer prompts {len(pending)} ({reviewer_tokens} tokens), skipped {len(codes) - len(pending)}"
    )
    totals = []
    for i, (header, reader) in enumerate(zip(headers, readers, strict=True)):
        mappings = chosen[i * len(FIELDS) : (i + 1) * len(FIELDS)]
        values, _ = verified_totals(header, reader, FIELDS, mappings, repair=repair)
        totals.append(values)
    return totals


def expected_totals(i):
    return dict(zip(FIELDS, (333 + 3 * i, 273 + 3 * i, 33, 6, 60 + 3 * i, 168)))


def collect(path, *, codes=None, controls=True):
    codes = list(tasks()) if codes is None else list(codes)
    plans, scores, x, p_tokens, r_tokens = model_pair(codes, controls=controls)
    n = len(codes)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            code=np.array(codes),
            planner=plans,
            review=scores[:n],
            x=x[:n],
            tokens=np.stack(
                (p_tokens, r_tokens[:n], r_tokens[n:])
                if controls
                else (p_tokens, r_tokens),
                axis=1,
            ),
            **({"solo": scores[n:]} if controls else {}),
            model=QWEN,
            layer=LAYER,
            source=np.array([SMOL]),
        )


def load_traces(path, *, codes=None, controls=True):
    from analysis_probe import read_arrays

    names = {
        "code": "U",
        "planner": "f",
        "review": "f",
        "solo": "f",
        "x": "f",
        "tokens": "iu",
        "model": "U",
        "layer": "iu",
        "source": "U",
    }
    shapes = {"planner": 10, "review": 10, "solo": 10, "tokens": 3, "x": WIDTH}
    if not controls:
        del names["solo"], shapes["solo"]
        shapes["tokens"] = 2
    expected = list(tasks()) if codes is None else list(codes)
    data = read_arrays(path, fields=names, matrices=tuple(shapes), optional=())
    if (
        not np.array_equal(data["code"], expected)
        or data["model"] != QWEN
        or not np.array_equal(data["source"], [SMOL])
        or data["layer"] != LAYER
    ):
        raise ValueError("Unexpected models or task order")
    for key, width in shapes.items():
        a = data[key]
        if a.shape != (len(expected), width) or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key}")
    if (data["tokens"] <= 0).any():
        raise ValueError("Expected positive token counts")
    return data


def benchmark(data, policy):
    """Evaluate the import before and after checks. Unchecked values stay in memory."""
    from csv_guard import verified_totals
    from review_policy import alerts

    planner = data["planner"].argmax(1)
    reviewer = data["review"].argmax(1)
    solo = data["solo"].argmax(1)
    flags = alerts(policy, data["x"], data["review"], planner)
    # Only evaluation and the independent schema check can use the header as a key.
    inputs = list(fixtures())
    truth = np.array(
        [
            raw.splitlines()[0].split(",").index(field)
            for raw in inputs
            for field in FIELDS
        ]
    )
    wrong = reviewer != truth
    agree = planner == reviewer
    harm = agree & wrong & (solo == truth)
    print(
        f"{len(inputs)} CSVs, {len(truth)} mappings | correct: planner {(planner == truth).sum()}, reviewer alone {(solo == truth).sum()}, with peer {(~wrong).sum()}"
    )
    print(
        f"Agreements {agree.sum()}, wrong agreements {(agree & wrong).sum()}, harmful switches {harm.sum()}, helpful switches {(agree & ~wrong & (solo != truth)).sum()}"
    )
    print(
        "Prompt token counts (planner, reviewer, diagnostic controls):",
        data["tokens"].sum(0).tolist(),
    )
    strategies = {
        "unchecked": np.zeros_like(wrong),
        **flags,
        "all headers": np.ones_like(wrong),
    }
    results = {}
    for name, check in strategies.items():
        totals_ok = 0
        for i, raw in enumerate(inputs):
            reader = csv.reader(io.StringIO(raw))
            header = next(reader)
            rows = list(reader)
            s = slice(i * len(FIELDS), (i + 1) * len(FIELDS))
            if name == "all headers":
                totals, _ = verified_totals(
                    header, iter(rows), FIELDS, reviewer[s].tolist(), repair=True
                )
            else:
                # Offline ablations only. An out-of-bounds index is an import failure.
                corrected = np.where(check[s], truth[s], reviewer[s])
                if (corrected >= len(header)).any():
                    continue
                totals = {
                    f: sum(int(r[j]) for r in rows) for f, j in zip(FIELDS, corrected)
                }
            # Derive expected totals independently from the synthetic source records.
            totals_ok += int(totals == expected_totals(i))
        results[name] = {
            "checked": int(check.sum()),
            "stopped": int((check & wrong).sum()),
            "harmful_caught": int((check & harm).sum()),
            "correct_checked": int((check & ~wrong).sum()),
            "wrong_left": int((wrong & ~check).sum()),
            "passing_files": totals_ok,
        }
        print(name, results[name])
    for i in np.flatnonzero(harm)[:3]:
        print(
            f"CSV {i // len(FIELDS) + 1}, {FIELDS[i % len(FIELDS)]}: alone {solo[i]}, proposed {planner[i]}, agreed {reviewer[i]}, corrected {truth[i]}"
        )
    return results


def run_import(header, reader, plan, logits, x, policy, repair):
    """Apply the gate in the real read path. There is no unchecked live mode."""
    from csv_guard import verified_totals
    from review_policy import alerts

    predictions = logits.argmax(1)
    flags = alerts(policy, x, logits, plan)
    for i, field in enumerate(FIELDS):
        print(
            f"{field}: proposed {plan[i]}, reviewed {predictions[i]}, confidence alert {bool(flags['gap'][i])}, network alert {bool(flags['hybrid'][i])}"
        )
    totals, decisions = verified_totals(
        header, reader, FIELDS, predictions.tolist(), repair=repair
    )
    for field, decision in zip(FIELDS, decisions):
        if decision.stopped:
            print(
                f"STOPPED wrong mapping for {field}. Resumed with column {decision.column}."
            )
    return totals


def main():
    from csv_guard import ReviewRequired
    from review_policy import load_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("handoffs.npz"))
    parser.add_argument("--policy", type=Path, default=Path("review-policy.npz"))
    parser.add_argument(
        "--early",
        action="store_true",
        help="Live check before review. Without --input, benchmark repair on all fixtures.",
    )
    parser.add_argument(
        "--collect", action="store_true", help="Run both models into a fresh --file"
    )
    parser.add_argument(
        "--supplier",
        type=int,
        choices=range(1, N_FILES + 1),
        help="Process just this fixture. Pause by default.",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Allow unique header repairs on a single import",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Run live on a local CSV with the six supported fields",
    )
    args = parser.parse_args()
    if args.early and (args.collect or args.supplier):
        parser.error("--early runs fresh models. Use alone or with --input")
    if args.repair and not (args.supplier or args.input):
        parser.error("--repair needs --supplier or --input")
    if args.input and (args.supplier or args.collect):
        parser.error("Use --input alone or with --repair")
    try:
        if args.early and not args.input:
            readers = [csv.reader(io.StringIO(raw)) for raw in fixtures()]
            totals = early_import([next(r) for r in readers], readers, True)
            passing = sum(t == expected_totals(i) for i, t in enumerate(totals))
            print(f"Correct imports: {passing}/{len(totals)}")
            if passing != N_FILES:
                raise ReviewRequired("Incorrect import in early mode")
            return
        policy = None if args.early else load_policy(args.policy)
        if args.input:
            with args.input.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, [])
                if sorted(header) != sorted(FIELDS):
                    raise ReviewRequired(
                        "Expected each of the six warehouse fields exactly once"
                    )
                if args.early:
                    print(
                        "Released totals",
                        early_import([header], [reader], args.repair)[0],
                    )
                    return
                plans, reviews, hidden, _, _ = model_pair(
                    list(header_tasks(header)), controls=False
                )
                print(
                    "Released totals",
                    run_import(
                        header,
                        reader,
                        plans.argmax(1),
                        reviews,
                        hidden,
                        policy,
                        args.repair,
                    ),
                )
            return
        if args.collect:
            if args.file.exists() or args.file.suffix != ".npz":
                parser.error("Choose a new --file ending in .npz")
            collect(args.file)
        data = load_traces(args.file)
        if args.supplier:
            i = args.supplier - 1
            reader = csv.reader(io.StringIO(list(fixtures())[i]))
            header = next(reader)
            s = slice(i * len(FIELDS), (i + 1) * len(FIELDS))
            print(
                "Released totals",
                run_import(
                    header,
                    reader,
                    data["planner"][s].argmax(1),
                    data["review"][s],
                    data["x"][s],
                    policy,
                    args.repair,
                ),
            )
        else:
            benchmark(data, policy)
    except (ReviewRequired, csv.Error) as exc:
        parser.exit(2, f"PAUSED: {exc}. No totals released.\n")


if __name__ == "__main__":
    main()
