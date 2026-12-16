# CascadeBrake Python integration

Use this module when two agents choose from the **same fixed menu** and your application can verify an option before acting. It uses the Python standard library. Hidden states and model credentials stay outside this interface.

Install from a local checkout with `python -m pip install .` or copy `cascadebrake.py` into your application. The package includes the handoff check only. Experiments, model weights, the workflow example and saved runs stay in the repository.

## Example

Suppose one agent recommends a column for the order count. A reviewer independently selected column 1, then accepted the proposal for column 0. Only the header can resolve this example.

```python
from cascadebrake import review

header = ("shipped", "ordered", "returned")

def is_order_count(index):
    return header.count("ordered") == 1 and header[index] == "ordered"

result = review(
    proposed=0,
    independent=1,
    final=0,
    count=len(header),
    verify=is_order_count,
    repair=True,
)
print(result)  # Review(adopted_change=True, status='repaired', choice=1)
if result.choice is None:
    raise RuntimeError("Hold the import for review")
print(header[result.choice])  # ordered
```

A zero is a valid choice. Check for `None` explicitly. Use the returned choice for downstream work. Keep all side effects outside the verifier.

## What each field means

- `proposed` is the first agent's zero-based selection.
- `independent` is the reviewer's choice from a separate prompt without the proposal. This extra call costs tokens unless you already have the independent result.
- `final` is the reviewer's choice after seeing the proposal. Preserve the exact menu order across all three calls.
- `adopted_change` records a change to match the suggestion. Both helpful and harmful changes can trigger it.
- `verify` must be a trusted, deterministic check returning a Python boolean. Exceptions propagate to the caller. Keep the handoff paused if verification fails.
- `repair` defaults to `False`. Enabling it allows a search across the remaining options when the final choice fails. Bound the menu size and verification cost in your application.

| Status | Meaning | Returned choice |
| --- | --- | --- |
| `unverified` | No verifier provided | `None` |
| `verified` | The final selection passes | Final selection |
| `paused` | Verification failed and no unique repair was made | `None` |
| `repaired` | Exactly one alternative passed and repair was enabled | Passing alternative |

The guard verifies a final choice even when nobody changed their mind. Where the header or a similarly cheap contract already gives the answer, use that check directly. This module has no learned detector and cannot determine whether an arbitrary natural-language claim is true.
