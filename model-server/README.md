# Model services

The three model APIs are managed independently from the application stack by
`docker-compose.models.yml`.

## Start and stop

Run from the project root. All services download their model weights from
Hugging Face on first start and reuse the project cache at
`./cache/huggingface`.

```bash
docker compose -f docker-compose.models.yml up -d --build
docker compose -f docker-compose.models.yml ps
docker compose -f docker-compose.models.yml logs -f model-llm
docker compose -f docker-compose.models.yml stop
```

The single command above builds the custom SGLang image, starts the LLM,
embedding, and reranker services, and downloads all four model assets on the
first start: the LLM checkpoint, DFlash drafter, embedding model, and
reranker model.

The copied source is under
`model-server/remote-sglang-qwen36-90token/`. It is the SGLang/DFlash setup
from the model host, including the NVFP4 compatibility patch. No model
weights are required in the source archive or at a fixed host path.

The launch uses a fixed `RANDOM_SEED` (default `999751739`) so DFLASH produces
reproducible planner/answer comparisons across restarts. Override it when a
different experiment seed is required.

The first start downloads model weights and pulls the required Docker images,
including `vllm/vllm-openai:latest`. Make sure the new machine has Internet
access, NVIDIA Container Toolkit, enough disk space, and a compatible GPU.

## Local endpoints

| Service | Model | Host endpoint |
| --- | --- | --- |
| LLM | `nvidia/Qwen3.6-35B-A3B-NVFP4` (auto-discovered by backend) | `http://127.0.0.1:8027/v1` |
| Embedding | `qwen3-embedding-0.6b` | `http://127.0.0.1:8017/v1` |
| Reranker | `qwen3-reranker-0.6b` | `http://127.0.0.1:8018/v1` |

Once the model services are started, the backend uses Docker DNS names
(`model-llm`, `model-embedding`, and `model-reranker`) on the shared
`banking-rag` network.

The model cache is outside the source model directories and is recreated at
`cache/huggingface` on the new machine. The LLM runs in text-only mode because
the current banking RAG API sends text;
the multimodal vision path is intentionally disabled to leave GPU capacity for
the embedding and reranker services.

## Quick checks

```bash
curl http://127.0.0.1:8027/health
curl http://127.0.0.1:8017/health
curl http://127.0.0.1:8018/health
curl http://127.0.0.1:8000/health
```

If the model compose project is stopped, recreate the backend after starting
the model services:

```bash
docker compose up -d --no-deps backend
```
