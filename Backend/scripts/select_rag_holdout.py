"""Select a deterministic, balanced holdout from the labelled RAG cases.

The evaluator stores expectations about route/evidence/terms, not answer
strings.  Keep every source case represented, then add language/surface
variants in a stable order so a run can be reproduced after a code change.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

VARIANT_ORDER = {
    "exact": 0,
    "accentless": 1,
    "punctuation": 2,
    "polite_wrapper": 3,
}


def load_cases(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def select_cases(cases: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        grouped[int(case["source_case"])].append(case)

    ordered_groups = [
        sorted(
            group,
            key=lambda item: (
                VARIANT_ORDER.get(str(item.get("variant")), 99),
                str(item.get("case_id", "")),
            ),
        )
        for _, group in sorted(grouped.items())
    ]

    selected: list[dict[str, Any]] = []
    # First pass gives every source case its canonical and accentless surface
    # where available. This keeps the holdout broad instead of concentrating
    # all rows in the first few benchmark topics.
    for variant_index in (0, 1):
        for group in ordered_groups:
            if len(selected) >= target:
                return selected
            if len(group) > variant_index:
                selected.append(group[variant_index])

    # Fill the remaining budget with the next surface variant per source case,
    # preserving source-case round robin and deterministic ordering.
    depth = 2
    while len(selected) < target:
        added = False
        for group in ordered_groups:
            if depth < len(group) and len(selected) < target:
                selected.append(group[depth])
                added = True
        if not added:
            break
        depth += 1

    if len(selected) < target:
        raise ValueError(f"Only {len(selected)} cases available; need {target}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=120)
    args = parser.parse_args()

    selected = select_cases(load_cases(args.input), args.target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in selected),
        encoding="utf-8",
    )
    print(json.dumps({"cases": len(selected), "output": str(args.output)}))


if __name__ == "__main__":
    main()
