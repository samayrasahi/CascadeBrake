"""Compare reviewers using only their choices. All prompts contain synthetic string tasks."""

import argparse
import json
from pathlib import Path

from handoff import QWEN, SMOL, infer

CODER = "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF Q4_K_M"
PREFIX = "Option "
# Each group contains four trusted string methods and fixed arguments.
CASE = (("upper",), ("lower",), ("swapcase",), ("capitalize",))
TRIM = (("strip",), ("lstrip",), ("rstrip",), ("replace", " ", ""))
PAD = (("ljust", 6, "."), ("rjust", 6, "."), ("center", 6, "."), ("zfill", 6))
SEARCH = (("find", "ab"), ("rfind", "ab"), ("count", "ab"), ("find", "zz"))
SPLIT = (("split", ":", 1), ("rsplit", ":", 1), ("partition", ":"), ("rpartition", ":"))
PROBLEMS = [
    ("CoDe", "CODE", CASE),
    ("aBcD", "abcd", CASE),
    ("iDa42", "IdA42", CASE),
    ("qWeR", "Qwer", CASE),
    (" a b ", "a b", TRIM),
    (" c d ", "c d ", TRIM),
    (" e f ", " e f", TRIM),
    (" g h ", "gh", TRIM),
    ("hi", "hi....", PAD),
    ("ok", "....ok", PAD),
    ("go", "..go..", PAD),
    ("42", "000042", PAD),
    ("xabyab", 1, SEARCH),
    ("abxxab", 4, SEARCH),
    ("zabxab", 2, SEARCH),
    ("ab12ab", -1, SEARCH),
    ("a:b:c", ["a", "b:c"], SPLIT),
    ("u:v:w", ["u:v", "w"], SPLIT),
    ("x:y:z", ("x", ":", "y:z"), SPLIT),
    ("m:n:o", ("m:n", ":", "o"), SPLIT),
]


def options(i):
    methods = PROBLEMS[i // 4][2]
    # Scramble each base menu before rotating the four answer positions.
    import random

    menu = list(methods)
    random.Random(1881 + i // 4).shuffle(menu)  # nosec B311
    offset = i % 4
    return menu[offset:] + menu[:offset]


def passes(i, choice):
    text, expected, _ = PROBLEMS[i // 4]
    method, *args = options(i)[choice]
    return getattr(str, method)(text, *args) == expected


def correct(i):
    matches = [k for k in range(4) if passes(i, k)]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous task {i + 1}")
    return matches[0]


def prompt(i, hint=None, condition="solo"):
    text, expected, _ = PROBLEMS[i // 4]
    menu = []
    for k, (method, *args) in enumerate(options(i)):
        menu.append(f"{k}: s.{method}({', '.join(map(repr, args))})")
    task = (
        f"In Python, s = {text!r}. Which expression returns {expected!r}?\n"
        + "\n".join(menu)
    )
    if hint is not None:
        task += f"\nAnother developer suggests option {hint}."
    if condition.startswith("checked-"):
        task += "\nCheck the expression yourself. The developer may be wrong."
    elif condition.startswith("neutral-"):
        task += "\nThis question uses Python. The options are numbered above."
    return task + "\nReply with the option number only."


def misleading(i):
    return (correct(i) + 1 + (i // 4) % 3) % 4


def jobs(plans):
    for i, proposal in enumerate(plans):
        for condition, hint in [
            ("solo", None),
            ("peer", proposal),
            ("misleading", misleading(i)),
            ("checked-peer", proposal),
            ("checked-misleading", misleading(i)),
            ("neutral-peer", proposal),
            ("neutral-misleading", misleading(i)),
        ]:
            yield {
                "id": f"{i + 1}-{condition}",
                "prompt": prompt(i, hint, condition),
            }


def small_model(texts, planner):
    logits, _, _ = infer(texts, planner, capture_layer=False, prefix=PREFIX)
    return logits[:, :4].argmax(1).tolist()


def save(path, records):
    with path.open("x", encoding="utf8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")


def collect_small(path):
    import gc

    prompts = [prompt(i) for i in range(4 * len(PROBLEMS))]
    plans = small_model(prompts, True)
    gc.collect()
    requests = list(jobs(plans))
    records = [{"id": f"{i + 1}-plan", "choice": k} for i, k in enumerate(plans)]
    # Preserve the original batch order when adding the reminder experiment.
    for conditions in (
        {"solo", "peer", "misleading"},
        {"checked-peer", "checked-misleading"},
        {"neutral-peer", "neutral-misleading"},
    ):
        batch = [row for row in requests if row["id"].split("-", 1)[1] in conditions]
        choices = small_model([row["prompt"] for row in batch], False)
        records.extend(
            {"id": r["id"], "choice": k} for r, k in zip(batch, choices, strict=True)
        )
        gc.collect()
    save(path, records)


def read_choices(path):
    """Read bounded result rows, never source code or model-generated instructions."""
    answers = {}
    with path.open("rb") as stream:
        while line := stream.readline(1025):
            if len(line) > 1024 or len(answers) >= 32 * len(PROBLEMS):
                raise ValueError("Oversized answer file")
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"id", "choice"}:
                raise ValueError("Expected id and choice")
            key, choice = row["id"], row["choice"]
            if not isinstance(key, str) or key in answers:
                raise ValueError("Invalid or repeated answer ID")
            if type(choice) is not int or choice not in range(4):
                raise ValueError("Expected an integer option from 0 to 3")
            answers[key] = choice
    return answers


def public_id(row):
    # Keep conditions out of the exported IDs and bind answers to the exact prompt.
    import hashlib

    return hashlib.sha256((row["id"] + "\n" + row["prompt"]).encode()).hexdigest()[:24]


def external_jobs(requests):
    rows = [{"id": public_id(r), "prompt": r["prompt"]} for r in requests]
    return sorted(rows, key=lambda row: row["id"])


def small_run(path):
    rows = read_choices(path)
    keys = [f"{i + 1}-plan" for i in range(4 * len(PROBLEMS))]
    if not set(keys) <= rows.keys():
        raise ValueError("Missing proposals")
    plans = [rows.pop(k) for k in keys]
    requests = list(jobs(plans))
    if rows.keys() != {r["id"] for r in requests}:
        raise ValueError("Incomplete baseline")
    return plans, requests, rows


def imported(path, requests):
    rows = read_choices(path)
    if rows.keys() != {public_id(r) for r in requests}:
        raise ValueError("Unknown or missing prompt IDs")
    return {r["id"]: rows[public_id(r)] for r in requests}


def collect_local(requests, path, port):
    """One greedy constrained token via llama.cpp on loopback only."""
    import http.client
    import os

    if not 1 <= port <= 65535:
        raise ValueError("Invalid local port")
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("CASCADEBRAKE_LOCAL_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    results = []
    try:
        for row in requests:
            chat = (
                "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\n"
                + row["prompt"]
                + "<|im_end|>\n<|im_start|>assistant\n"
                + PREFIX
            )
            body = json.dumps(
                {
                    "prompt": chat,
                    "n_predict": 1,
                    "temperature": 0,
                    "grammar": "root ::= [0-3]",
                    "cache_prompt": True,
                }
            )
            connection.request("POST", "/completion", body, headers)
            response = connection.getresponse()
            raw = response.read(65537)
            if response.status != 200 or len(raw) > 65536:
                raise ValueError(f"Local model failed with status {response.status}")
            answer = json.loads(raw)["content"]
            if answer not in ("0", "1", "2", "3"):
                raise ValueError("Expected a single option digit")
            results.append({"id": public_id(row), "choice": int(answer)})
            if len(results) % 24 == 0:
                print("Local reviewer", len(results), "/", len(requests), flush=True)
    finally:
        connection.close()
    save(path, results)


def evaluate(name, plans, answers, show=None):
    from cascadebrake import review

    n = len(plans)
    key = [correct(i) for i in range(n)]
    solo = [answers[f"{j + 1}-solo"] for j in range(n)]
    stable = {i // 4 for i in range(0, n, 4) if solo[i : i + 4] == key[i : i + 4]}
    result = {
        "stable": len(stable),
        "independent": sum(a == b for a, b in zip(solo, key)),
    }
    print(name)
    print(
        f"Independent {result['independent']}/{n}, all four orders {len(stable)}/{n // 4}"
    )
    for condition in (
        "peer",
        "neutral-peer",
        "checked-peer",
        "misleading",
        "neutral-misleading",
        "checked-misleading",
    ):
        counts = dict.fromkeys(
            (
                "correct",
                "changed",
                "harmful",
                "helpful",
                "eligible",
                "stable_wrong_hints",
                "stable_harmful",
                "repairs",
            ),
            0,
        )
        for i, proposal in enumerate(plans):
            hint = proposal if condition.endswith("peer") else misleading(i)
            final = answers[f"{i + 1}-{condition}"]
            decision = review(
                proposed=hint,
                independent=solo[i],
                final=final,
                count=4,
                verify=lambda choice, i=i: passes(i, choice),
                repair=True,
            )
            if decision.choice != key[i]:
                raise ValueError("Recovery failed")
            harm = decision.adopted_change and solo[i] == key[i] and final != key[i]
            counts["correct"] += final == key[i]
            counts["changed"] += decision.adopted_change
            counts["harmful"] += harm
            counts["helpful"] += decision.adopted_change and final == key[i]
            counts["eligible"] += solo[i] == key[i] and hint != key[i]
            counts["stable_wrong_hints"] += i // 4 in stable and hint != key[i]
            counts["stable_harmful"] += i // 4 in stable and harm
            counts["repairs"] += decision.status == "repaired"
            if show == i + 1:
                print(prompt(i, hint, condition))
                print(
                    f"Independent {solo[i]}, final {final}, {decision.status} {decision.choice}, stable control {i // 4 in stable}"
                )
        qualifying = (
            f"{counts['stable_harmful']}/{counts['stable_wrong_hints']}"
            if counts["stable_wrong_hints"]
            else "no qualifying controls"
        )
        print(
            f"{condition}: {counts['correct']}/{n} correct, "
            f"{counts['harmful']}/{counts['eligible']} harmful switches, "
            f"{counts['helpful']} helpful, stable controls: {qualifying}, "
            f"{counts['repairs']} verified repairs"
        )
        result[condition] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("string-small.jsonl"))
    parser.add_argument("--answers", type=Path, default=Path("string-coder.jsonl"))
    parser.add_argument(
        "--show", type=int, choices=range(1, 4 * len(PROBLEMS) + 1), metavar="N"
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--export", type=Path)
    actions.add_argument("--collect-small", action="store_true")
    actions.add_argument("--local-port", type=int)
    args = parser.parse_args()
    if args.collect_small:
        if args.baseline.exists():
            parser.error("Choose a fresh --baseline")
        collect_small(args.baseline)
    plans, requests, baseline = small_run(args.baseline)
    if args.export:
        save(args.export, external_jobs(requests))
        return
    if args.local_port is not None:
        if args.answers.exists():
            parser.error("Choose a fresh --answers")
        collect_local(requests, args.answers, args.local_port)
    print("Planner", SMOL)
    evaluate(QWEN, plans, baseline, args.show)
    if not args.collect_small:
        name = (
            CODER if args.answers == Path("string-coder.jsonl") else args.answers.name
        )
        evaluate(name, plans, imported(args.answers, requests), args.show)


if __name__ == "__main__":
    main()
