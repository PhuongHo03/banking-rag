ARG SGLANG_IMAGE=lmsysorg/sglang@sha256:44abe1937f1f55f38fc175399a885d0db3a16adac9fe903f8643491b30e40b09
FROM ${SGLANG_IMAGE}

COPY patches/patch_dflash.py /tmp/patch_dflash.py
RUN python3 /tmp/patch_dflash.py \
    /sgl-workspace/sglang/python/sglang/srt/speculative/dflash_worker_v2.py \
    && rm /tmp/patch_dflash.py
