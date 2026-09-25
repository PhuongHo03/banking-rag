# Qwen3.6 NVFP4 + DFlash on DGX Spark

A reproducible SGLang setup for serving:

- Target: [`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)
- Drafter: [`z-lab/Qwen3.6-35B-A3B-DFlash`](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash)
- Hardware: NVIDIA DGX Spark / GB10 / SM121 / aarch64
- API: OpenAI-compatible endpoint on port `8001`

This setup keeps the target in NVIDIA's ModelOpt mixed NVFP4/FP8 format and the small DFlash model in BF16. The DFlash KV cache uses FP8 through FlashInfer.

> [!WARNING]
> This repository patches a moving SGLang development image. The patch is intentionally strict and stops the Docker build if upstream source no longer matches. Check upstream before carrying the patch forward.

## Why this repository exists

The stock configurations did not work for this exact combination:

1. Stable SGLang incorrectly routed the NVIDIA checkpoint as uniform `w4afp8`.
2. A recent `dev-cu13` image correctly loads it as `modelopt_mixed`, but its DFlash worker accessed `ModelRunner.attn_backend` before initialization.
3. DFlash performs draft sampling through the target LM head. A packed NVFP4 target requires the target quantization method instead of a raw matrix multiplication.
4. The model-card's FA4 draft backend fails on Spark with:
   ```text
   AssertionError: Paged KV not supported on SM 12.0 in this PR
   ```
   FlashInfer works on SM121.
5. DGX Spark's 128 GB is unified system/GPU memory. Unbounded cache sizing caused the Linux OOM killer to terminate SGLang.

The image patch and conservative memory defaults here address those issues.

## Tested environment

- DGX Spark, NVIDIA GB10
- Ubuntu 24.04.4 LTS, aarch64
- NVIDIA driver `580.159.03`
- CUDA container runtime `13.0.1`
- Base image `lmsysorg/sglang:dev-cu13`
- Tested base digest: `sha256:44abe1937f1f55f38fc175399a885d0db3a16adac9fe903f8643491b30e40b09`
- SGLang `0.0.0.dev1+g2b3d9ad37`
- FlashInfer `0.6.12`

## Quick start

### 1. Prerequisites

- NVIDIA Container Toolkit configured for Docker
- Docker with `--gpus all` working
- Hugging Face CLI authenticated for any gated model access

```bash
hf auth login
```

### 2. Download the models (optional)

```bash
./scripts/download-models.sh
```

The script populates the shared Hugging Face cache. The Docker Compose setup
can also download both models automatically, so this step is only needed when
you want to prewarm the cache before starting SGLang.

### 3. Build and launch

```bash
./scripts/run.sh
```

First startup downloads or loads the weights and then performs FlashInfer
autotuning. The script leaves automatic restart disabled until the health check
succeeds, preventing a bad configuration from repeatedly OOMing the host.

### 4. Test the endpoint

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/v1/models

curl http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/Qwen3.6-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "Write a short CUDA optimization tip."}],
    "max_tokens": 128,
    "temperature": 0
  }'
```

### 5. Benchmark

```bash
./scripts/benchmark.sh

# Example concurrency test
NUM_PROMPTS=24 CONCURRENCY=12 ./scripts/benchmark.sh
```

## Tested performance

Matched random workload: 1,024 input tokens, 256 output tokens, concurrency 1, four measured requests.

| Metric | Baseline NVFP4 | NVFP4 + DFlash | Change |
|---|---:|---:|---:|
| Output throughput | 64.31 tok/s | **112.27 tok/s** | **1.75x** |
| Mean TPOT | 14.62 ms | **7.87 ms** | 46% lower |
| Mean E2E latency | 3.98 s | **2.27 s** | 43% lower |
| Mean accept length | — | **4.33** | block size 8 |

Synthetic results are not a substitute for benchmarking real prompts. DFlash gains depend heavily on workload and acceptance rate.

## Memory defaults

The tested launch uses:

```text
context length:          131,072
requested concurrency:  32
max total tokens:        1,000,000
max Mamba cache size:    64
memory fraction:         0.65
draft window:            4,096
DFlash block size:       8
CUDA graph max batch:    32
```

SGLang currently reduces effective running concurrency to 12 under these conservative cache limits. This leaves roughly 55–60 GB available after initialization and avoids exhausting Spark's unified memory.

Override settings with environment variables:

```bash
CONTEXT_LENGTH=65536 \
MAX_TOTAL_TOKENS=1200000 \
MEM_FRACTION_STATIC=0.65 \
./scripts/run.sh
```

Raise cache limits gradually while watching both:

```bash
free -h
nvidia-smi
```

Do not treat `nvidia-smi` memory as independent VRAM on DGX Spark. It shares physical memory with the operating system.

## Important implementation choices

### Let SGLang auto-detect the target quantization

Do **not** pass `--quantization w4afp8`. A compatible build should report:

```text
quant=modelopt_mixed
quant_algo=MIXED_PRECISION
Detected ModelOpt FP8 checkpoint
Detected nvfp4 checkpoint
```

### Keep the DFlash weights unquantized initially

The included model is BF16 and only about 0.4B parameters. It consumed less than 1 GB in the tested process. Quantizing it is unlikely to save enough to justify acceptance-rate and compatibility risks without a separately validated draft checkpoint.

### Use FlashInfer for draft attention on Spark

The upstream model-card command uses FA4 on B200. Its current paged-KV implementation does not work on the Spark SM121 path. This setup uses:

```text
--speculative-draft-attention-backend flashinfer
```

### Use the 4K compact draft window

The draft checkpoint declares a 4,096-token sliding window. Passing:

```text
--speculative-draft-window-size 4096
```

enables SGLang's compact draft-cache bookkeeping and matches the checkpoint configuration.

## Patch details

`patches/patch_dflash.py` modifies the DFlash worker inside the SGLang image to:

1. Defer the Mamba attention-backend method check until backend initialization is complete.
2. Safely invoke the post-verification Mamba state commit method.
3. Route draft LM-head sampling through the target's quantization method when the target LM head is packed/quantized.

The target still verifies every proposed token, so speculative decoding preserves the target model's output distribution.

## Troubleshooting

### `Weight output_partition_size ... not divisible by ... block_n`

The image is too old or routed the checkpoint as `w4afp8`. Use a recent build with ModelOpt mixed-precision support and do not force a quantization argument.

### `ModelRunner has no attribute attn_backend`

The DFlash worker and current ModelRunner initialization order are mismatched. Build the patched image in this repository.

### `Paged KV not supported on SM 12.0`

Do not use FA4 draft attention on Spark. Use FlashInfer.

### Host becomes unresponsive or scheduler exits with `-9`

Check:

```bash
dmesg -T | grep -i -E 'oom|out of memory|killed process'
```

Lower `MAX_TOTAL_TOKENS`, `MAX_MAMBA_CACHE_SIZE`, or `MEM_FRACTION_STATIC`. Avoid enabling an automatic restart loop until startup succeeds.

### Startup pauses for several minutes

This is usually FlashInfer autotuning. A successful log contains:

```text
Running FlashInfer autotune
FlashInfer autotune completed
Capture target verify CUDA graph end
Capture draft verify CUDA graph end
The server is fired up and ready to roll!
```

## Security

The default server has no API key and listens on all interfaces because it uses Docker host networking. Restrict access with a firewall, Tailscale ACLs, or a trusted reverse proxy before exposing port `8001` publicly.

## Upstream references

- [SGLang issue #26967](https://github.com/sgl-project/sglang/issues/26967) — NVIDIA Qwen3.6 NVFP4 support
- [SGLang PR #27906](https://github.com/sgl-project/sglang/pull/27906) — ModelOpt mixed NVFP4 support
- [SGLang PR #30078](https://github.com/sgl-project/sglang/pull/30078) — mixed-precision ModelOpt routing
- [SGLang PR #30119](https://github.com/sgl-project/sglang/pull/30119) — DFlash/ModelOpt mixed follow-up
- [DFlash checkpoint and instructions](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash)

## License

Apache-2.0. See [`LICENSE`](LICENSE). SGLang and the model checkpoints retain their respective upstream licenses.
