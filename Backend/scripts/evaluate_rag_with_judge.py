"""Simple RAG evaluator: call banking RAG, then score with an OpenAI-compatible LLM judge."""
from __future__ import annotations
import argparse, asyncio, json, os, time, uuid
from pathlib import Path
from typing import Any
import httpx

DEFAULT_RUBRIC = ("Chấm vừa phải cho chatbot banking: ưu tiên đúng ý và bám tài liệu, không bắt buộc "
                  "trùng từng chữ. Hỏi lại hợp lý khi thiếu dữ kiện là tốt; bịa số liệu/chính sách là lỗi nghiêm trọng.")

def load_jsonl(path: Path, limit: int) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows[:limit] if limit else rows

def parse_json(text: str) -> dict[str, Any]:
    text = text.replace("```json", "").replace("```", "").strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1] if start >= 0 and end > start else text)

async def judge_case(client, args, case, rag_result):
    prompt = {"task": "Đánh giá câu trả lời chatbot RAG banking", "question": case["question"],
              "reference_answer": case.get("reference_answer"), "expected_terms": case.get("expected_terms", []),
              "rag_output": rag_result.get("answer"), "answerable": rag_result.get("answerable"),
              "citations": rag_result.get("citations", []), "rubric": case.get("rubric") or args.rubric,
              "scoring": "Chấm 4 chiều correctness, groundedness, completeness, clarity, mỗi chiều 0-25 điểm. Tổng tối đa 100. PASS nếu tổng >=63/100 và không critical_error; BORDERLINE 50-62; FAIL <=49 hoặc critical_error.",
              "output_schema": {"scores": {"correctness": 0, "groundedness": 0, "completeness": 0, "clarity": 0}, "critical_error": False, "reason": "", "missing_or_wrong": []}}
    body = {"model": args.judge_model, "temperature": 0, "max_tokens": 500,
            "messages": [{"role": "system", "content": "Chỉ trả JSON hợp lệ, không markdown."},
                         {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}]}
    headers = {"Content-Type": "application/json"}
    if args.api_key: headers["Authorization"] = f"Bearer {args.api_key}"
    r = await client.post(args.judge_url.rstrip("/") + "/chat/completions", json=body, headers=headers, timeout=args.timeout)
    r.raise_for_status()
    data = r.json(); content = data["choices"][0]["message"].get("content", "")
    result = parse_json(content); scores = result.get("scores", {})
    result["total"] = sum(int(scores.get(k, 0)) for k in ("correctness", "groundedness", "completeness", "clarity"))
    result["label"] = "FAIL" if result.get("critical_error") or result["total"] <= 49 else "BORDERLINE" if result["total"] <= 62 else "PASS"
    return result

async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=Path("reports/rag_eval_cases_general.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("reports/judge_eval"))
    p.add_argument("--rag-url", default=os.getenv("RAG_URL", "http://127.0.0.1:8000/v1/rag/query"))
    p.add_argument("--judge-url", default=os.getenv("JUDGE_BASE_URL", "http://192.168.2.74:8027/v1"))
    p.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "auto")); p.add_argument("--api-key", default=os.getenv("JUDGE_API_KEY", ""))
    p.add_argument("--timeout", type=float, default=120); p.add_argument("--concurrency", type=int, default=2); p.add_argument("--limit", type=int, default=0); p.add_argument("--rubric", default=DEFAULT_RUBRIC)
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True); cases = load_jsonl(args.cases, args.limit)
    async with httpx.AsyncClient() as client:
        headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
        if args.judge_model == "auto":
            r = await client.get(args.judge_url.rstrip("/") + "/models", headers=headers, timeout=args.timeout); r.raise_for_status(); args.judge_model = r.json()["data"][0]["id"]
        sem = asyncio.Semaphore(max(1, args.concurrency))
        async def run(case):
            started = time.perf_counter(); item = {"case_id": case.get("case_id"), "question": case["question"], "input": case}
            try:
                async with sem: rr = await client.post(args.rag_url, json={"question": case["question"], "session_id": case.get("session_id") or f"judge-{uuid.uuid4().hex}"}, timeout=args.timeout)
                rr.raise_for_status(); item["rag_output"] = rr.json()
                async with sem: item["judge"] = await judge_case(client, args, case, item["rag_output"])
            except Exception as e:
                item["error"] = f"{type(e).__name__}: {e}"; item["judge"] = {"label": "FAIL", "total": 0, "reason": "Không gọi/chấm được case."}
            item["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1); return item
        results = await asyncio.gather(*(run(c) for c in cases))
    counts = {x: sum(i["judge"].get("label") == x for i in results) for x in ("PASS", "BORDERLINE", "FAIL")}; scores = [i["judge"]["total"] for i in results]
    summary = {"total": len(results), "pass": counts["PASS"], "borderline": counts["BORDERLINE"], "fail": counts["FAIL"], "pass_rate": round(counts["PASS"] / len(results), 4) if results else 0, "average_score": round(sum(scores) / len(scores), 2) if scores else 0, "score_scale": "0-100", "judge_model": args.judge_model, "threshold": "PASS >= 63/100; BORDERLINE 50-62; FAIL <=49 or critical_error"}
    (args.output_dir / "report.json").write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "review_cases.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in results if i["judge"].get("label") in ("BORDERLINE", "FAIL")), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__": asyncio.run(main())
