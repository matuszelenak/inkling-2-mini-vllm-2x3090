# Inkling 2 Mini on Ampere (sm_86): the official vLLM image for this model plus
# the changes needed to run it on RTX 3090s. Not supported by a vLLM release:
# vLLM targets Blackwell, Hopper and DGX Spark for this model in this build
# (vllm-project/vllm#69028). An upstream Ampere path, vllm-project/vllm#69165,
# merged on 2026-11-27 and is in the nightlies, not in a release or this image.
#
# Base: the image the vLLM recipe names, pinned by index digest (tag pushed
# 2026-11-20; vLLM 0.1.dev25855+g7cb5dae22, torch 2.14.0+cu130, Triton 3.8.0,
# humming-kernels 0.1.20). Both scripts check they are patching that build
# and fail the build otherwise: bump the digest and re-derive, do not force.
FROM vllm/vllm-openai:inkling-2-mini@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e

COPY install_sm86_kernels.py apply_sm86_patch.py patches/sm86-tune.diff patches/sm86-fp8kv.diff \
     patches/draft_vocab_rank.json \
     csrc/inkling_sm80_cuda.cu csrc/build.sh /tmp/sm86/

# 1. Compiled kernels. The image's _C / _moe_C extensions are Blackwell-only;
#    swap in the general-arch ones from the matching per-commit wheel
#    (downloaded from wheels.vllm.ai, sha256-pinned).
# 2. Python. Five anchored edits: capability floor 90 -> 80; conv+mix, the
#    router GEMM and the vision tower onto the fallbacks DGX Spark already
#    uses; Triton emits no griddepcontrol and requests no PDL launch below
#    sm_90.
# 3. Tuning (patches/sm86-tune.diff, applied with no fuzz): the Ampere kernels
#    of snailbrainx/inkling-2-mini-sm80 v3 with this repo's sm_86 configs,
#    draft-length policy, reduced draft vocabulary and conv-state cache, and
#    an all-gather over the NVLink pair. INKLING_SM86_TUNE at run time keeps
#    a comma list of adaptive, dvocab, convtail, humming, router, tiles,
#    nvlgather (without convtail the server needs --max-num-batched-tokens
#    2048); INKLING_SM80_NO_* switch off single kernels (NOTES.md, "Tuning").
#    patches/draft_vocab_rank.json is the token ranking the reduced draft
#    vocabulary reads (English text and code).
# 4. Two small CUDA extensions, compiled here with the image's own nvcc (no
#    GPU needed): csrc/inkling_sm80_cuda.cu (conv/mix, routing, loop
#    controller and drafter kernels; sm_80 code, which sm_86 and sm_89 run)
#    and the all-gather kernel inside tp2_nvlink.py.
# 5. FP8 KV cache (patches/sm86-fp8kv.diff): E4M3 encoded and decoded in
#    software, for --kv-cache-dtype fp8 only; the default bf16 cache does not
#    reach it (NOTES.md, "FP8 KV cache").
RUN set -eux; \
    site="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    test -d "$site/vllm/models/inkling2"; \
    python3 /tmp/sm86/install_sm86_kernels.py "$site"; \
    python3 /tmp/sm86/apply_sm86_patch.py "$site"; \
    patch -p1 --fuzz=0 -d "$site" < /tmp/sm86/sm86-tune.diff; \
    patch -p1 --fuzz=0 -d "$site" < /tmp/sm86/sm86-fp8kv.diff; \
    install -m 644 /tmp/sm86/draft_vocab_rank.json "$site/vllm/models/inkling2/draft_vocab_rank.json"; \
    OUT_DIR="$site/vllm/models/inkling2/_sm80" bash /tmp/sm86/build.sh; \
    ls "$site"/vllm/models/inkling2/_sm80/_inkling_sm80_cuda*.so; \
    python3 -c 'import importlib.util, sys; \
spec = importlib.util.spec_from_file_location("tp2_nvlink", sys.argv[1]); \
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); \
mod.prebuild("8.0"); assert mod._load_built() is not None' \
        "$site/vllm/distributed/device_communicators/tp2_nvlink.py"; \
    python3 -m py_compile "$site/vllm/models/inkling2/quant_config.py" \
        "$site/vllm/models/inkling2/__init__.py" \
        "$site/vllm/models/inkling2/speculator.py" \
        "$site/vllm/models/inkling2/_sm80/inkling_sm80_cuda.py" \
        "$site/vllm/models/inkling2/_sm80/inkling_sm80_moe_align.py" \
        "$site/vllm/models/inkling2/nvidia/vision.py" \
        "$site/vllm/models/inkling2/nvidia/attention.py" \
        "$site/vllm/models/inkling2/nvidia/dspark.py" \
        "$site/vllm/models/inkling2/nvidia/loop.py" \
        "$site/vllm/models/inkling2/nvidia/model.py" \
        "$site/vllm/models/inkling2/nvidia/moe.py" \
        "$site/vllm/models/inkling2/nvidia/ops/attention.py" \
        "$site/vllm/models/inkling2/nvidia/ops/attention_sm90.py" \
        "$site/vllm/models/inkling2/nvidia/ops/conv_mix.py" \
        "$site/vllm/models/inkling2/nvidia/ops/gemv.py" \
        "$site/vllm/models/inkling2/nvidia/ops/linear.py" \
        "$site/vllm/models/inkling2/nvidia/ops/moe_sm90.py" \
        "$site/vllm/models/inkling2/nvidia/ops/sconv.py" \
        "$site/vllm/models/inkling2/nvidia/ops/nvfp4.py" \
        "$site/vllm/models/inkling2/nvidia/ops/__init__.py" \
        "$site/vllm/models/inkling/nvidia/sconv_swa_attn.py" \
        "$site/vllm/distributed/device_communicators/cuda_communicator.py" \
        "$site/vllm/distributed/device_communicators/tp2_nvlink.py" \
        "$site/vllm/v1/core/sched/scheduler.py" \
        "$site/vllm/v1/spec_decode/dynamic/adaptive_k.py" \
        "$site/triton/language/extra/cuda/gdc.py" \
        "$site/triton/backends/nvidia/compiler.py"; \
    rm -rf /tmp/sm86
