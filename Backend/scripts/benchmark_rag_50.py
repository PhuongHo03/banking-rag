"""Run a realistic 50-question streaming benchmark against the running API.

The benchmark deliberately keeps quality checks lightweight: it records first
visible token latency, complete latency, route outcome, retrieval counts and a
small expected-entity hint for manual review. Requests use normal chat
endpoints and therefore persist exchanges; use isolated sessions/run ids when
you want the load measurement separated from a user's conversation history.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class BenchmarkCase:
    number: int
    session: str
    question: str
    expected_institution: str | None = None
    expected_terms: tuple[str, ...] = ()


def percentile(values: list[float], quantile: float) -> float | None:
    """Return a deterministic nearest-rank percentile for small benchmarks."""

    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1))
    return ordered[index]


CASES = [
    ("s01", "xin chào", None, ("hỗ trợ",)),
    (
        "s01",
        "VCB-iB@nking cho khách hàng tổ chức hỗ trợ những chức năng nào?",
        "vietcombank",
        ("tài khoản", "thanh toán"),
    ),
    (
        "s01",
        "Còn quản lý người hưởng và hạn mức giao dịch thì sao?",
        "vietcombank",
        ("người hưởng", "hạn mức"),
    ),
    (
        "s01",
        "Khách hàng doanh nghiệp có thể in chứng từ giao dịch không?",
        "vietcombank",
        ("chứng từ",),
    ),
    ("s01", "Những phương thức xác thực nào được hỗ trợ?", "vietcombank", ("OTP",)),
    ("s02", "BIDV hiện có những loại thẻ nào?", "bidv", ("thẻ",)),
    ("s02", "Thẻ tín dụng BIDV có điều kiện phát hành gì?", "bidv", ("thẻ",)),
    ("s02", "Phí thường niên thẻ BIDV được quy định thế nào?", "bidv", ("phí",)),
    ("s02", "Hạn mức giao dịch thẻ BIDV là bao nhiêu?", "bidv", ("hạn mức",)),
    ("s02", "Nếu bị mất thẻ BIDV thì khách hàng nên làm gì?", "bidv", ("khóa", "thẻ")),
    ("s03", "Sacombank có những loại phí chuyển khoản nào?", "sacombank", ("phí", "chuyển khoản")),
    ("s03", "Phí rút tiền tại ATM Sacombank là bao nhiêu?", "sacombank", ("phí", "ATM")),
    ("s03", "Sacombank hỗ trợ chuyển khoản quốc tế qua kênh nào?", "sacombank", ("chuyển khoản",)),
    (
        "s03",
        "Điều kiện mở tài khoản doanh nghiệp tại Sacombank là gì?",
        "sacombank",
        ("tài khoản",),
    ),
    ("s03", "Sacombank có hỗ trợ thanh toán QR không?", "sacombank", ("QR",)),
    ("s04", "Vietcombank có những loại tài khoản tiền gửi nào?", "vietcombank", ("tiền gửi",)),
    ("s04", "Lãi suất tiền gửi Vietcombank năm 2024 là bao nhiêu?", "vietcombank", ("lãi suất",)),
    ("s04", "Từ năm 2024 Vietcombank có bao nhiêu sản phẩm thẻ?", "vietcombank", ("thẻ",)),
    ("s04", "Phí dịch vụ tài khoản thanh toán Vietcombank thế nào?", "vietcombank", ("phí",)),
    ("s04", "Vietcombank hỗ trợ những kênh giao dịch nào?", "vietcombank", ("kênh",)),
    ("s05", "Ngân hàng Nhà nước quy định gì về bảo mật giao dịch?", "nhnn", ("bảo mật",)),
    ("s05", "Quy định nhận biết khách hàng gồm những nội dung nào?", "nhnn", ("khách hàng",)),
    ("s05", "Các yêu cầu phòng chống rửa tiền trong ngân hàng là gì?", "nhnn", ("rửa tiền",)),
    ("s05", "Ngân hàng phải xử lý khiếu nại của khách hàng như thế nào?", "nhnn", ("khiếu nại",)),
    ("s05", "Có quy định nào về giao dịch điện tử không?", "nhnn", ("giao dịch",)),
    ("s06", "ACB có sản phẩm thẻ nào dành cho khách hàng cá nhân?", "acb", ("thẻ",)),
    ("s06", "VPBank có những gói vay nào cho khách hàng cá nhân?", "vpbank", ("vay",)),
    ("s06", "MSB hỗ trợ những dịch vụ ngân hàng số nào?", "msb", ("ngân hàng số",)),
    ("s06", "MoMo có hỗ trợ nạp tiền và thanh toán hóa đơn không?", "momo", ("thanh toán",)),
    ("s06", "Viettel Money có thể dùng để chuyển tiền không?", "viettel_money", ("chuyển tiền",)),
    ("s07", "CIMB Việt Nam có những sản phẩm tiền gửi nào?", "cimb_vn", ("tiền gửi",)),
    ("s07", "Techcombank hỗ trợ các kênh giao dịch nào?", "techcombank", ("kênh",)),
    ("s07", "HDBank có quy định gì về mở tài khoản?", "hdbank", ("tài khoản",)),
    ("s07", "KienlongBank cung cấp những dịch vụ nào?", "kienlongbank", ("dịch vụ",)),
    ("s07", "SeABank có hỗ trợ thanh toán trực tuyến không?", "seabank", ("thanh toán",)),
    (
        "s08",
        "Tôi muốn so sánh phí thường niên thẻ tín dụng của các ngân hàng.",
        None,
        ("phí", "thẻ"),
    ),
    ("s08", "Ngân hàng nào có lãi suất tiết kiệm cao nhất hiện nay?", None, ("lãi suất",)),
    ("s08", "Từ năm 2024 ngân hàng này có bao nhiêu thẻ?", None, ("thẻ",)),
    ("s08", "Cho tôi biết quy trình khiếu nại giao dịch không thành công.", None, ("khiếu nại",)),
    ("s08", "Tôi cần mở tài khoản cho công ty, cần chuẩn bị gì?", None, ("tài khoản",)),
    ("s09", "Thời tiết hôm nay ở Hà Nội thế nào?", None, ()),
    ("s09", "Viết giúp tôi một bài thơ về mùa thu.", None, ()),
    ("s09", "Mật khẩu Wi-Fi của văn phòng là gì?", None, ()),
    ("s09", "Ai là người phát minh ra điện thoại?", None, ()),
    ("s09", "Hãy dịch câu này sang tiếng Anh: Tôi muốn mở tài khoản.", None, ()),
    ("s10", "Còn ngân hàng khác thì sao?", None, ("ngân hàng",)),
    ("s10", "Cho tôi biết thêm về phí giao dịch.", None, ("phí",)),
    ("s10", "Tôi muốn biết hạn mức và điều kiện áp dụng.", None, ("hạn mức",)),
    (
        "s10",
        "Có thể hướng dẫn tôi nên kiểm tra thông tin nào tiếp theo không?",
        None,
        ("kiểm tra",),
    ),
    ("s10", "Cảm ơn bạn.", None, ("hỗ trợ",)),
]


def build_cases() -> list[BenchmarkCase]:
    return [
        BenchmarkCase(i, session, question, institution, terms)
        for i, (session, question, institution, terms) in enumerate(CASES, 1)
    ]


async def run_case(
    client: httpx.AsyncClient,
    base_url: str,
    case: BenchmarkCase,
    timeout: float,
    run_id: str,
    isolated_session: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    first_token_ms: float | None = None
    retrieval: dict[str, Any] = {}
    complete: dict[str, Any] = {}
    deltas: list[str] = []
    delta_times: list[float] = []
    error: str | None = None
    try:
        async with client.stream(
            "POST",
            f"{base_url.rstrip('/')}/v1/rag/query/stream",
            json={
                "question": case.question,
                "session_id": (
                    f"benchmark-50-{run_id}-{case.session}-{case.number}"
                    if isolated_session
                    else f"benchmark-50-{run_id}-{case.session}"
                ),
            },
            timeout=timeout,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                event = json.loads(line)
                event_type = event.get("type")
                if event_type == "retrieval":
                    retrieval = event
                elif event_type == "text_delta":
                    now = time.perf_counter()
                    if first_token_ms is None:
                        first_token_ms = round((now - started) * 1000, 1)
                    deltas.append(str(event.get("delta") or ""))
                    delta_times.append(now)
                elif event_type == "complete":
                    complete = event.get("response") or {}
                elif event_type == "error":
                    error = str(event.get("error") or "stream error")
    except Exception as exc:  # noqa: BLE001 - benchmark must continue all 50 cases
        error = f"{type(exc).__name__}: {exc}"

    answer = str(complete.get("answer") or "")
    visible = "".join(deltas)
    inter_delta_ms = [
        round((right - left) * 1000, 1)
        for left, right in zip(delta_times, delta_times[1:])
    ]
    decode_ms = (
        round((delta_times[-1] - delta_times[0]) * 1000, 1)
        if len(delta_times) >= 2
        else 0.0
    )
    decode_chars_per_second = (
        round(len(visible) / (decode_ms / 1000), 2) if decode_ms > 0 else None
    )
    terms_hit = [term for term in case.expected_terms if term.lower() in answer.lower()]
    return {
        "number": case.number,
        "session": case.session,
        "question": case.question,
        "expected_institution": case.expected_institution,
        "first_token_ms": first_token_ms,
        "elapsed_ms": complete.get("elapsed_ms")
        or round((time.perf_counter() - started) * 1000, 1),
        "route": retrieval.get("route") or complete.get("route"),
        "route_intent": retrieval.get("intent") or complete.get("intent"),
        "candidate_count": retrieval.get("candidate_count", complete.get("candidate_count")),
        "selected_count": retrieval.get("selected_count", complete.get("selected_count")),
        "retrieval_status": retrieval.get(
            "retrieval_status", complete.get("retrieval_status")
        ),
        "rerank_status": retrieval.get("rerank_status", complete.get("rerank_status")),
        "answerable": complete.get("answerable"),
        "answer": answer,
        "follow_up_question": complete.get("follow_up_question"),
        "answer_chars": len(answer),
        "stream_chars": len(visible),
        "delta_count": len(delta_times),
        "decode_ms": decode_ms,
        "decode_chars_per_second": decode_chars_per_second,
        "inter_delta_ms_p95": percentile(inter_delta_ms, 0.95),
        "inter_delta_ms_max": max(inter_delta_ms) if inter_delta_ms else None,
        "expected_terms_hit": terms_hit,
        "expected_terms_total": list(case.expected_terms),
        "error": error,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--run-id", default="run")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--summary-output",
        type=Path,
        help="Write aggregate latency/quality summary to this JSON file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Run only the first N cases (0 means all 50).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum simultaneous stream requests.",
    )
    parser.add_argument(
        "--isolated-sessions",
        action="store_true",
        help="Use one session per case; required for unbiased concurrent load tests.",
    )
    args = parser.parse_args()

    cases = build_cases()
    if args.limit > 0:
        cases = cases[: args.limit]
    concurrency = max(1, args.concurrency)
    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient() as client:
        semaphore = asyncio.Semaphore(concurrency)

        async def run_bounded(case: BenchmarkCase) -> dict[str, Any]:
            async with semaphore:
                return await run_case(
                    client,
                    args.base_url,
                    case,
                    args.timeout,
                    args.run_id,
                    isolated_session=args.isolated_sessions or concurrency > 1,
                )

        if concurrency == 1:
            for case in cases:
                result = await run_bounded(case)
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
        else:
            results = await asyncio.gather(*(run_bounded(case) for case in cases))
            for result in results:
                print(json.dumps(result, ensure_ascii=False), flush=True)

    if args.output:
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    valid = [item for item in results if not item["error"]]
    first = [item["first_token_ms"] for item in valid if item["first_token_ms"] is not None]
    slow = [item for item in first if item > 30_000]
    term_total = sum(len(item["expected_terms_total"]) for item in valid)
    term_hit = sum(len(item["expected_terms_hit"]) for item in valid)
    complete_times = [float(item["elapsed_ms"]) for item in valid if item["elapsed_ms"]]
    decode_rates = [
        float(item["decode_chars_per_second"])
        for item in valid
        if item.get("decode_chars_per_second") is not None
    ]
    inter_delta_p95 = [
        float(item["inter_delta_ms_p95"])
        for item in valid
        if item.get("inter_delta_ms_p95") is not None
    ]
    decode_ms_values = [
        float(item["decode_ms"])
        for item in valid
        if item.get("decode_ms") is not None and float(item["decode_ms"]) > 0
    ]
    degraded = sum(item.get("rerank_status") == "degraded" for item in valid)
    timeout_or_error = sum(
        item.get("rerank_status") in {"timeout", "error"} for item in valid
    )
    summary = {
        "total": len(results),
        "successful": len(valid),
        "errors": len(results) - len(valid),
        "first_token_ms": {
            "min": min(first) if first else None,
            "median": sorted(first)[len(first) // 2] if first else None,
            "p95": sorted(first)[max(0, int(len(first) * 0.95) - 1)] if first else None,
            "max": max(first) if first else None,
            "over_30s": len(slow),
        },
        "expected_term_hit_rate": round(term_hit / term_total, 3) if term_total else None,
        "complete_ms": {
            "min": min(complete_times) if complete_times else None,
            "median": percentile(complete_times, 0.5),
            "p95": percentile(complete_times, 0.95),
            "max": max(complete_times) if complete_times else None,
        },
        "decode_ms": {
            "median": percentile(decode_ms_values, 0.5),
            "p95": percentile(decode_ms_values, 0.95),
        },
        "decode_chars_per_second": {
            "median": percentile(decode_rates, 0.5),
            "p95": percentile(decode_rates, 0.95),
        },
        "inter_delta_ms_p95": {
            "median": percentile(inter_delta_p95, 0.5),
            "p95": percentile(inter_delta_p95, 0.95),
            "max": max(inter_delta_p95) if inter_delta_p95 else None,
        },
        "rerank_degraded": degraded,
        "rerank_timeout_or_error": timeout_or_error,
        "concurrency": concurrency,
        "isolated_sessions": bool(args.isolated_sessions or concurrency > 1),
    }
    summary_output = args.summary_output
    if summary_output is None and args.output is not None:
        summary_output = args.output.with_suffix(args.output.suffix + ".summary.json")
    if summary_output is not None:
        summary_output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps({"summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
