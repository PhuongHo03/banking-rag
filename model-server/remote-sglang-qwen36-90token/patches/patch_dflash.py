#!/usr/bin/env python3
"""Patch SGLang DFlash for ModelOpt NVFP4 targets and current ModelRunner init order."""

from pathlib import Path
import sys


def replace_once(source: str, old: str, new: str, name: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one {name!r} block, found {count}")
    return source.replace(old, new, 1)


def main(path: str) -> None:
    target = Path(path)
    source = target.read_text()

    source = replace_once(
        source,
        "from sglang.srt.managers.tp_worker import TpModelWorker\n",
        "from sglang.srt.managers.tp_worker import TpModelWorker\n"
        "from sglang.srt.layers.logits_processor import "
        "should_apply_lm_head_quant_method\n",
        "logits processor import",
    )

    source = replace_once(
        source,
        '''        self._need_mamba_verify_commit = (
            self.model_runner.mambaish_config is not None
            and hasattr(
                self.model_runner.attn_backend, "update_mamba_state_after_mtp_verify"
            )
        )
''',
        '''        # ModelRunner.attn_backend is initialized later during memory-pool setup
        # in current SGLang dev builds. DFlash only needs to know here whether
        # the model is Mamba/GDN-like; method availability is checked at commit time.
        self._need_mamba_verify_commit = self.model_runner.mambaish_config is not None
''',
        "deferred attention backend check",
    )

    source = replace_once(
        source,
        '''        weight = lm_head.weight  # [local_vocab_padded, hidden]
        weight_dtype = weight.dtype
        num_tokens = int(hidden_states.shape[0])
        out_tokens = torch.empty(
            (num_tokens,), dtype=torch.long, device=hidden_states.device
        )

        def _cast_hs(x: torch.Tensor) -> torch.Tensor:
            return x if x.dtype == weight_dtype else x.to(weight_dtype)

        if not hasattr(lm_head, "shard_indices"):
''',
        '''        weight = lm_head.weight  # [local_vocab_padded, hidden] or packed quantized layout
        weight_dtype = weight.dtype
        quant_method = getattr(lm_head, "quant_method", None)
        apply_quant_lm_head = should_apply_lm_head_quant_method(lm_head, quant_method)
        num_tokens = int(hidden_states.shape[0])
        out_tokens = torch.empty(
            (num_tokens,), dtype=torch.long, device=hidden_states.device
        )

        def _cast_hs(x: torch.Tensor) -> torch.Tensor:
            if apply_quant_lm_head:
                # ModelOpt FP4/NVFP4 kernels reject fp32 draft hidden states.
                target_dtype = getattr(
                    self.target_worker.model_runner.model_config, "dtype", None
                )
                if target_dtype is None:
                    target_dtype = torch.bfloat16
                return x if x.dtype == target_dtype else x.to(target_dtype)
            return x if x.dtype == weight_dtype else x.to(weight_dtype)

        def _lm_head_logits(hs: torch.Tensor) -> torch.Tensor:
            if apply_quant_lm_head:
                return quant_method.apply(lm_head, hs, None)
            return torch.matmul(hs, weight.T)

        if not hasattr(lm_head, "shard_indices"):
''',
        "quantized LM head helpers",
    )

    source = replace_once(
        source,
        "                logits = torch.matmul(hs, weight.T)\n",
        "                logits = _lm_head_logits(hs)\n",
        "unsharded LM head call",
    )

    base_matmul = "base_logits = torch.matmul(hs, weight[:num_org].T)"
    if source.count(base_matmul) != 2:
        raise RuntimeError(
            f"Expected exactly two base LM head matmuls, found {source.count(base_matmul)}"
        )
    source = source.replace(base_matmul, "base_logits = _lm_head_logits(hs)[:, :num_org]")

    source = replace_once(
        source,
        '''                added_logits = torch.matmul(
                    hs, weight[added_slice_start:added_slice_end].T
                )
''',
        '''                added_logits = _lm_head_logits(hs)[
                    :, added_slice_start:added_slice_end
                ]
''',
        "added-vocabulary LM head call",
    )

    source = replace_once(
        source,
        '''        attn_backend = self.target_worker.model_runner.attn_backend

        last_correct_step_indices = commit_lens.to(torch.int64) - 1
''',
        '''        attn_backend = getattr(self.target_worker.model_runner, "attn_backend", None)
        update_fn = getattr(attn_backend, "update_mamba_state_after_mtp_verify", None)
        if update_fn is None:
            return

        last_correct_step_indices = commit_lens.to(torch.int64) - 1
''',
        "safe Mamba commit lookup",
    )

    source = replace_once(
        source,
        "        attn_backend.update_mamba_state_after_mtp_verify(\n",
        "        update_fn(\n",
        "Mamba commit call",
    )

    target.write_text(source)
    print(f"Patched {target}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} DFLASH_WORKER_PATH")
    main(sys.argv[1])
