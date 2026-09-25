"""Replay evidence-first conversations; preserve responses for source review.

Uses separate diagnostic sessions; does not modify existing conversations.
Route assertions are operational checks, not a factual quality score.
"""
import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx


async def main() -> None:
    cases = [
        ["tôi muốn mở thẻ", "mở thẻ ở techcombank", "thẻ ghi nợ"],
        ["Tôi muốn mở tài khoản ở BIDV", "cho doanh nghiệp"],
        ["xin chào", "?"],
    ]
    results = []
    async with httpx.AsyncClient(timeout=45) as client:
        for questions in cases:
            session_id = "quality-evidence-first-" + uuid4().hex[:10]
            for question in questions:
                deltas = []
                response = None
                async with client.stream(
                    "POST", "http://127.0.0.1:8000/v1/rag/query/stream",
                    json={"question": question, "session_id": session_id},
                ) as stream:
                    stream.raise_for_status()
                    async for line in stream.aiter_lines():
                        if not line:
                            continue
                        event = json.loads(line)
                        if event["type"] == "text_delta":
                            deltas.append(event["delta"])
                        elif event["type"] == "complete":
                            response = event["response"]
                result = {"question": question, "response": response, "stream": "".join(deltas)}
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
    output = Path("reports/evidence_first_conversation.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for result in results:
        assert result["response"] is not None, result["question"]
    for index in (1, 2, 3, 4):
        assert results[index]["response"]["route"] == "rag", results[index]["question"]
        assert results[index]["response"]["selected_count"] > 0, results[index]["question"]
    assert results[5]["response"]["route"] == "direct"


if __name__ == "__main__":
    asyncio.run(main())
