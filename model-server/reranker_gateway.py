"""Cohere-compatible gateway for Qwen3-Reranker using vLLM generation."""

from __future__ import annotations

import asyncio
import math
import os
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


MODEL_ID = os.environ.get(
    "RERANKER_MODEL_ID",
    os.environ.get("RERANKER_MODEL_DIR", "Qwen/Qwen3-Reranker-0.6B"),
)
MAX_LENGTH = int(os.environ.get("RERANKER_MAX_LENGTH", "2048"))
GPU_MEMORY_UTILIZATION = float(
    os.environ.get("RERANKER_GPU_MEMORY_UTILIZATION", "0.05")
)
PORT = int(os.environ.get("RERANKER_PORT", "8000"))
MAX_CONCURRENCY = max(1, int(os.environ.get("RERANKER_MAX_CONCURRENCY", "8")))
BATCH_WINDOW_MS = max(0, int(os.environ.get("RERANKER_BATCH_WINDOW_MS", "8")))
QUEUE_POLICY_VERSION = os.environ.get("RERANKER_QUEUE_POLICY_VERSION", "v2").lower()
MAX_QUEUE_SIZE = max(1, int(os.environ.get("RERANKER_MAX_QUEUE_SIZE", "64")))
MAX_BATCH_PAIRS = max(
    1,
    int(os.environ.get("RERANKER_MAX_BATCH_PAIRS", str(MAX_CONCURRENCY * 20))),
)
INSTRUCTION = os.environ.get(
    "RERANKER_INSTRUCTION",
    "Given a web search query, retrieve relevant passages that answer the query",
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=False,
    padding_side="left",
)
tokenizer.pad_token = tokenizer.eos_token

model = LLM(
    model=MODEL_ID,
    tensor_parallel_size=1,
    max_model_len=MAX_LENGTH,
    enable_prefix_caching=True,
    gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
    dtype="bfloat16",
)

true_token = tokenizer("yes", add_special_tokens=False).input_ids[0]
false_token = tokenizer("no", add_special_tokens=False).input_ids[0]
sampling_params = SamplingParams(
    temperature=0,
    max_tokens=1,
    logprobs=20,
    allowed_token_ids=[true_token, false_token],
)

prefix_tokens = tokenizer.encode(
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the "
    "Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
    "<|im_end|>\n<|im_start|>user\n",
    add_special_tokens=False,
)
suffix_tokens = tokenizer.encode(
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    add_special_tokens=False,
)


class RerankRequest(BaseModel):
    model: str | None = None
    query: str = Field(min_length=1, max_length=4000)
    documents: list[str] = Field(min_length=1, max_length=64)
    top_n: int | None = None
    return_documents: bool = False


app = FastAPI(title="Qwen3 Reranker Gateway", docs_url=None, redoc_url=None)
# vLLM's offline ``LLM.generate`` is not safe to call from multiple Python
# threads. Queue requests and micro-batch them in one engine call instead. It
# gives concurrent HTTP clients continuous batching without corrupting the
# engine's internal IPC socket.
QueueItem = tuple[str, list[str], asyncio.Future[list[float]], float]
_request_queue: asyncio.Queue[QueueItem] = (
    asyncio.Queue(maxsize=MAX_QUEUE_SIZE if QUEUE_POLICY_VERSION == "v2" else 0)
)
_batch_worker_task: asyncio.Task[None] | None = None


def _prompt(query: str, document: str) -> TokensPrompt:
    body = (
        f"<Instruct>: {INSTRUCTION}\n\n"
        f"<Query>: {query}\n\n"
        f"<Document>: {document}"
    )
    body_tokens = tokenizer.encode(body, add_special_tokens=False)
    available = MAX_LENGTH - len(prefix_tokens) - len(suffix_tokens)
    if available <= 0:
        raise ValueError("RERANKER_MAX_LENGTH is too small for the reranker prompt")
    tokens = prefix_tokens + body_tokens[:available] + suffix_tokens
    return TokensPrompt(prompt_token_ids=tokens)


def _logprob(item: Any, token_id: int) -> float:
    if not item:
        return -10.0
    value = item.get(token_id)
    if value is None:
        value = item.get(str(token_id))
    if value is None:
        return -10.0
    return float(getattr(value, "logprob", value))


def _scores_from_outputs(outputs: list[Any]) -> list[float]:
    scores: list[float] = []
    for output in outputs:
        logprobs = output.outputs[0].logprobs
        final_logprobs = logprobs[-1] if logprobs else None
        yes_logprob = _logprob(final_logprobs, true_token)
        no_logprob = _logprob(final_logprobs, false_token)
        yes_score = math.exp(yes_logprob)
        no_score = math.exp(no_logprob)
        scores.append(yes_score / (yes_score + no_score))
    return scores


def _score_prompt_batch(prompts: list[TokensPrompt]) -> list[float]:
    outputs = model.generate(prompts, sampling_params, use_tqdm=False)
    return _scores_from_outputs(outputs)


async def _score_batch(items: list[QueueItem]) -> None:
    spans: list[tuple[int, int, asyncio.Future[list[float]]]] = []
    batch_started = time.perf_counter()
    queue_wait_ms = [
        (batch_started - enqueued_at) * 1000
        for _, _, _, enqueued_at in items
    ]
    try:
        prompts: list[TokensPrompt] = []
        for query, documents, future, _ in items:
            start = len(prompts)
            prompts.extend(_prompt(query, document) for document in documents)
            spans.append((start, len(prompts), future))
        tokenize_started = time.perf_counter()
        scores = await asyncio.to_thread(_score_prompt_batch, prompts)
        inference_ms = (time.perf_counter() - tokenize_started) * 1000
    except Exception as exc:
        for _, _, future, _ in items:
            if not future.done():
                future.set_exception(exc)
        return

    for start, end, future in spans:
        if not future.done():
            future.set_result(scores[start:end])
    print(
        "rerank_batch "
        f"requests={len(items)} pairs={len(prompts)} "
        f"queue_wait_ms_p95={sorted(queue_wait_ms)[max(0, int(len(queue_wait_ms) * 0.95) - 1)]:.1f} "
        f"inference_ms={inference_ms:.1f}",
        flush=True,
    )


async def _batch_worker() -> None:
    loop = asyncio.get_running_loop()
    batch_pair_limit = MAX_BATCH_PAIRS if QUEUE_POLICY_VERSION == "v2" else 10**9
    while True:
        first = await _request_queue.get()
        batch = [first]
        deadline = loop.time() + BATCH_WINDOW_MS / 1000
        pair_count = len(first[1])
        while len(batch) < MAX_CONCURRENCY and pair_count < batch_pair_limit:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                candidate = await asyncio.wait_for(_request_queue.get(), remaining)
                candidate_pairs = len(candidate[1])
                if pair_count + candidate_pairs > batch_pair_limit:
                    # Leave a large request for the next engine call. This
                    # prevents one burst from creating an unbounded prompt
                    # batch while preserving FIFO-ish admission.
                    _request_queue.put_nowait(candidate)
                    break
                batch.append(candidate)
                pair_count += candidate_pairs
            except TimeoutError:
                break
        try:
            await _score_batch(batch)
        finally:
            for _ in batch:
                _request_queue.task_done()


@app.on_event("startup")
async def start_batch_worker() -> None:
    global _batch_worker_task
    _batch_worker_task = asyncio.create_task(_batch_worker())


@app.on_event("shutdown")
async def stop_batch_worker() -> None:
    if _batch_worker_task is not None:
        _batch_worker_task.cancel()
        await asyncio.gather(_batch_worker_task, return_exceptions=True)


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": "qwen3-reranker-0.6b",
        "max_concurrency": str(MAX_CONCURRENCY),
        "max_queue_size": str(MAX_QUEUE_SIZE if QUEUE_POLICY_VERSION == "v2" else 0),
        "max_batch_pairs": str(MAX_BATCH_PAIRS if QUEUE_POLICY_VERSION == "v2" else 0),
        "queue_policy_version": QUEUE_POLICY_VERSION,
    }


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "qwen3-reranker-0.6b",
                "object": "model",
                "owned_by": "local-vllm",
            }
        ],
    }


@app.post("/v1/rerank")
async def rerank(request: RerankRequest) -> dict[str, Any]:
    started = time.perf_counter()
    loop = asyncio.get_running_loop()
    future: asyncio.Future[list[float]] = loop.create_future()
    try:
        _request_queue.put_nowait((request.query, request.documents, future, time.perf_counter()))
    except asyncio.QueueFull as exc:
        raise HTTPException(
            status_code=429,
            detail="Reranker queue is full; retry with backoff",
        ) from exc
    try:
        scores = await future
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    results = [
        {
            "index": index,
            "relevance_score": score,
            **(
                {"document": {"text": request.documents[index]}}
                if request.return_documents
                else {}
            ),
        }
        for index, score in enumerate(scores)
    ]
    results.sort(key=lambda item: item["relevance_score"], reverse=True)
    if request.top_n is not None and request.top_n > 0:
        results = results[: request.top_n]

    return {
        "id": f"rerank-{uuid.uuid4().hex}",
        "results": results,
        "meta": {
            "model": "qwen3-reranker-0.6b",
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "batch_window_ms": BATCH_WINDOW_MS,
            "max_batch_requests": MAX_CONCURRENCY,
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
