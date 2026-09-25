"""Build a deterministic, labelled RAG evaluation set from the smoke corpus.

The generated set intentionally stores expectations (route class, institution
hint and required answer terms), not answer strings. This keeps evaluation
grounded in semantic/operational checks rather than matching a hard-coded
response template. The source cases remain readable in
``benchmark_rag_50.py``; this script adds language and formatting variants so
the planner is tested against paraphrase without changing the corpus.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from benchmark_rag_50 import CASES


def _expected_route(source_case: int) -> str:
    if source_case in {1, 50}:
        return "direct"
    if source_case in {41, 42, 43, 44, 45}:
        return "unsupported"
    if source_case in {46, 47, 48, 49}:
        return "clarify"
    return "rag"


def _without_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def _variants(question: str) -> list[tuple[str, str]]:
    compact = " ".join(question.split())
    variants = [
        ("exact", compact),
        ("punctuation", re.sub(r"[!?。、]+$", "", compact)),
        ("polite_wrapper", f"Bạn có thể cho biết {compact.lower()}"),
        ("accentless", _without_accents(compact)),
    ]
    deduplicated: list[tuple[str, str]] = []
    seen: set[str] = set()
    for variant, value in variants:
        value = " ".join(value.split()).strip()
        if value and value not in seen:
            seen.add(value)
            deduplicated.append((variant, value))
    return deduplicated


def build_cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for number, (session, question, institution, terms) in enumerate(CASES, 1):
        for variant_index, (variant, text) in enumerate(_variants(question)):
            # Preserve the original session sequence only for exact cases. A
            # variant gets an isolated session because it is a paraphrase test,
            # not a continuation that should inherit a prior answer.
            case_session = (
                f"eval-{session}"
                if variant == "exact"
                else f"eval-{session}-{number:02d}-{variant}"
            )
            cases.append(
                {
                    "case_id": f"{number:03d}-{variant_index}",
                    "source_case": number,
                    "variant": variant,
                    "session": case_session,
                    "question": text,
                    "expected_route": _expected_route(number),
                    "expected_institution": institution,
                    "expected_terms": list(terms),
                    "requires_history": variant == "exact" and text.casefold().startswith("còn"),
                }
            )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/rag_eval_cases_20260919.jsonl"),
    )
    args = parser.parse_args()
    cases = build_cases()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases),
        encoding="utf-8",
    )
    print(json.dumps({"cases": len(cases), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
