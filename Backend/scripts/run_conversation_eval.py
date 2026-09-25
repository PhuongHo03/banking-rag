"""Exercise multi-turn persistence and planner history on independent sessions.

The conversation set is derived from labelled exact and accentless variants;
the runner does not compare answer prose to a template. It verifies that each
turn completes, that route/term diagnostics remain available, and that the
session reload contains the expected alternating six-message history with
contiguous sequence numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
from benchmark_rag_50 import BenchmarkCase, run_case


def load_sequences(path: Path, turns: int = 3) -> list[tuple[str, list[dict[str, Any]]]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exact: dict[str, list[dict[str, Any]]] = {}
    accentless: dict[str, list[dict[str, Any]]] = {}
    case_to_base: dict[int, str] = {}
    for row in rows:
        variant = str(row.get("variant") or "")
        session = str(row.get("session") or "")
        if not session.startswith("eval-s"):
            continue
        if variant == "exact" and "-" in session.removeprefix("eval-s"):
            continue
        target = exact if variant == "exact" else None
        if variant == "exact":
            case_to_base[int(row["source_case"])] = session
        elif variant == "accentless":
            # Accentless holdout rows intentionally use a one-case session
            # id; map them back to the source conversation so they can be
            # replayed as a real multi-turn history.
            target = accentless
            session = case_to_base.get(int(row["source_case"]), session)
        if target is None:
            continue
        target.setdefault(session, []).append(row)

    sequences: list[tuple[str, list[dict[str, Any]]]] = []
    for session in sorted(exact):
        exact_rows = sorted(exact[session], key=lambda item: int(item["source_case"]))
        accent_rows = sorted(accentless.get(session, []), key=lambda item: int(item["source_case"]))
        for label, selected in (("exact", exact_rows), ("accentless", accent_rows)):
            if len(selected) < turns:
                continue
            sequences.append((f"{session}-{label}", selected[:turns]))
    return sequences


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", type=Path, default=Path("reports/rag_eval_cases_general.jsonl"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/rag_conversation_results.json"),
    )
    parser.add_argument("--run-id", default="conversation-eval")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    sequences = load_sequences(args.cases, max(3, args.turns))[: max(1, args.limit)]
    results: list[dict[str, Any]] = []
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    async with httpx.AsyncClient() as client:
        async def run_sequence(sequence: tuple[str, list[dict[str, Any]]]) -> dict[str, Any]:
            conversation_id, rows = sequence
            started = time.perf_counter()
            turns_out: list[dict[str, Any]] = []
            async with semaphore:
                for raw in rows:
                    case = BenchmarkCase(
                        number=int(raw["source_case"]),
                        session=conversation_id,
                        question=str(raw["question"]),
                        expected_institution=raw.get("expected_institution"),
                        expected_terms=tuple(str(item) for item in raw.get("expected_terms", [])),
                    )
                    result = await run_case(
                        client,
                        args.base_url,
                        case,
                        args.timeout,
                        args.run_id,
                        isolated_session=False,
                    )
                    result["case_id"] = raw.get("case_id")
                    result["variant"] = raw.get("variant")
                    result["expected_route"] = raw.get("expected_route")
                    result["route_match"] = result.get("route") == raw.get("expected_route")
                    turns_out.append(result)

                session_id = f"benchmark-50-{args.run_id}-{conversation_id}"
                try:
                    response = await client.get(
                        f"{args.base_url.rstrip('/')}/v1/chat/sessions/{session_id}",
                        timeout=args.timeout,
                    )
                    response.raise_for_status()
                    detail = response.json()
                    messages = detail.get("messages") or []
                except Exception as exc:  # noqa: BLE001 - retain all conversation diagnostics
                    detail = {}
                    messages = []
                    history_error = f"{type(exc).__name__}: {exc}"
                else:
                    history_error = None

            sequence_numbers = [item.get("sequence_no") for item in messages]
            roles = [item.get("role") for item in messages]
            statuses = [
                (item.get("metadata") or {}).get("request_status")
                for item in messages
                if isinstance(item, dict)
            ]
            user_statuses = [
                (item.get("metadata") or {}).get("request_status")
                for item in messages
                if isinstance(item, dict) and item.get("role") == "user"
            ]
            assistant_statuses = [
                (item.get("metadata") or {}).get("execution_status")
                for item in messages
                if isinstance(item, dict) and item.get("role") == "assistant"
            ]
            return {
                "conversation_id": conversation_id,
                "session_id": f"benchmark-50-{args.run_id}-{conversation_id}",
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                "turns": turns_out,
                "history": {
                    "message_count": len(messages),
                    "sequence_numbers": sequence_numbers,
                    "roles": roles,
                    "request_statuses": statuses,
                    "contiguous": sequence_numbers == list(range(len(messages))),
                    "alternating": roles == ["user", "assistant"] * args.turns,
                    "all_completed": bool(user_statuses)
                    and all(status == "completed" for status in user_statuses)
                    and bool(assistant_statuses)
                    and all(status == "ok" for status in assistant_statuses),
                    "error": history_error,
                    "session": detail.get("session_id"),
                },
            }

        results = await asyncio.gather(*(run_sequence(item) for item in sequences))

    turns = [turn for item in results for turn in item["turns"]]
    history_ok = [
        item
        for item in results
        if item["history"]["message_count"] == args.turns * 2
        and item["history"]["contiguous"]
        and item["history"]["alternating"]
        and item["history"]["all_completed"]
        and not item["history"]["error"]
    ]
    summary = {
        "conversations": len(results),
        "turns": len(turns),
        "turn_errors": sum(bool(item.get("error")) for item in turns),
        "route_accuracy": round(
            sum(bool(item.get("route_match")) for item in turns) / len(turns), 3
        )
        if turns
        else None,
        "history_ok": len(history_ok),
        "history_failures": len(results) - len(history_ok),
        "concurrency": max(1, args.concurrency),
        "turns_per_conversation": args.turns,
    }
    output = {"summary": summary, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
