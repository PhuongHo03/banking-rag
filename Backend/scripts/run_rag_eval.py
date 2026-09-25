"""Run labelled planner/RAG evaluation cases and emit audit-friendly JSON.

This is intentionally a lightweight offline/holdout harness: it checks route
contract, expected terms, evidence/rerank status and latency. It does not judge
answer prose by exact string matching. Use a dedicated run id and isolated
sessions because the normal API persists exchanges.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from benchmark_rag_50 import BenchmarkCase, run_case


def load_cases(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    cases = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return cases[:limit] if limit > 0 else cases


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(len(ordered) * fraction) - 1))
    return ordered[index]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("reports/rag_eval_cases_20260919.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/rag_eval_results_20260919.json"),
    )
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--run-id", default="eval")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--isolated-sessions", action="store_true")
    args = parser.parse_args()

    raw_cases = load_cases(args.cases, args.limit)
    concurrency = max(1, args.concurrency)
    isolated_sessions = bool(args.isolated_sessions or concurrency > 1)
    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient() as client:
        semaphore = asyncio.Semaphore(concurrency)

        async def run_one(raw: dict[str, Any]) -> dict[str, Any]:
            case = BenchmarkCase(
                number=int(raw["source_case"]),
                session=str(raw["session"]),
                question=str(raw["question"]),
                expected_institution=raw.get("expected_institution"),
                expected_terms=tuple(str(item) for item in raw.get("expected_terms", [])),
            )
            async with semaphore:
                result = await run_case(
                    client,
                    args.base_url,
                    case,
                    args.timeout,
                    args.run_id,
                    isolated_session=isolated_sessions,
                )
            result["case_id"] = raw.get("case_id")
            result["variant"] = raw.get("variant")
            result["expected_route"] = raw.get("expected_route")
            result["route_match"] = (
                result.get("route") == raw.get("expected_route")
                if result.get("route")
                and raw.get("expected_route")
                and not (raw.get("requires_history") and isolated_sessions)
                else None
            )
            result["requires_history"] = bool(raw.get("requires_history"))
            result["history_expectation_unchecked"] = bool(
                raw.get("requires_history") and isolated_sessions
            )
            return result

        if concurrency == 1:
            for raw in raw_cases:
                results.append(await run_one(raw))
        else:
            results = await asyncio.gather(*(run_one(raw) for raw in raw_cases))

    valid = [item for item in results if not item.get("error")]
    route_checked = [item for item in valid if item.get("route_match") is not None]
    term_total = sum(len(item.get("expected_terms_total", [])) for item in valid)
    term_hits = sum(len(item.get("expected_terms_hit", [])) for item in valid)
    route_hits = sum(bool(item.get("route_match")) for item in route_checked)
    elapsed = [float(item["elapsed_ms"]) for item in valid if item.get("elapsed_ms")]
    summary = {
        "total": len(results),
        "successful": len(valid),
        "errors": len(results) - len(valid),
        "history_expectation_unchecked": sum(
            bool(item.get("history_expectation_unchecked")) for item in valid
        ),
        "route_accuracy": round(route_hits / len(route_checked), 3)
        if route_checked
        else None,
        "expected_term_hit_rate": round(term_hits / term_total, 3)
        if term_total
        else None,
        "complete_ms": {
            "p50": percentile(elapsed, 0.50),
            "p95": percentile(elapsed, 0.95),
            "p99": percentile(elapsed, 0.99),
            "max": max(elapsed) if elapsed else None,
        },
        "rerank_degraded": sum(item.get("rerank_status") == "degraded" for item in valid),
        "retrieval_empty_or_degraded": sum(
            item.get("retrieval_status") in {"empty", "degraded", "error"} for item in valid
        ),
        "concurrency": concurrency,
        "isolated_sessions": isolated_sessions,
    }
    output = {
        "summary": summary,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
