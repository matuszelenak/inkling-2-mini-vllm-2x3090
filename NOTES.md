# Port notes

How the Ampere port of Inkling 2 Mini works, what the tuning changed, how it compares with the other Ampere routes, and how it was checked. To just run it, see the [README](README.md). All measurements: [BENCH.md](BENCH.md).
## Status (2026-11-29)

- **Not supported upstream.** vLLM's Inkling 2 code targets Blackwell (SM100/103), Hopper (SM90) and DGX Spark (SM120/121). [vllm-project/vllm#69028](https://github.com/vllm-project/vllm/pull/69028) merged on 2026-11-21. The `inkling-2-mini` image was pushed the day before from that branch, and no vLLM release includes the model yet.
- **An upstream Ampere path has merged:** [vllm-project/vllm#69165](https://github.com/vllm-project/vllm/pull/69165), on 2026-11-27. It is in the nightlies, not in a release and not in the image this repo patches. When it ships in a release, start from that.
- **Pinned on purpose.** Base image by digest, wheel by sha256, every source edit anchored on the exact upstream text, the tuning patch applied with no fuzz. `docker build` fails on any other build of vLLM instead of patching it blindly.
- **Numerics follow vLLM's Hopper path:** BF16 activations against the NVFP4 / MXFP8 expert weights. The checkpoint was trained with quantized activations, which only Blackwell runs natively. Upstream reports the same GSM8K score on both paths, and the checks here agree.
- **Not the only Ampere route, and not the fastest on every row.** Twelve others appeared within two days of release, and their numbers move by the hour. [How it compares](#how-it-compares) has them next to these, including where they are ahead.

## What blocks Ampere, and what was changed

| # | Blocker | Where | Change |
|---|---|---|---|
| 0 | The image's compiled `_C` / `_moe_C` kernels are Blackwell-only (`TORCH_CUDA_ARCH_LIST="10.0+PTX 10.3+PTX"`): the first call fails with "no kernel image is available" | `install_sm86_kernels.py` | swap both for the general-architecture libraries from the per-commit wheel of the same main commit. Operator schemas are identical except the two fused inkling2 kernels below, which this path never calls |
| 1 | Capability floor: the `inkling2` quant method refuses anything below 9.0 before weights load | `quant_config.py` | 90 → 80 |
| 2 | Fused conv + mix kernel (`csrc/inkling2`) uses mbarriers and bulk async copies, built for sm_90/100/103 | `ops/conv_mix.py` | take the Triton `short_conv` + `attn_res` fallback that DGX Spark uses |
| 3 | Router GEMM uses TMA tensor descriptors and ~197 KB of shared memory (sm_86 has 99 KB) | `ops/linear.py` | take the DGX Spark path (no TMA, 2 stages) |
| 4 | About 25 Triton kernels use programmatic dependent launch (`griddepcontrol`, sm_90+ PTX) | Triton `gdc.py`, `compiler.py` | below sm_90 emit nothing and launch without PDL. Kernels then run in stream order, which is what `gdc_wait` waited for |
| 5 | Vision tower uses FlashAttention 3 (Hopper-only) | `nvidia/vision.py` | FlashAttention 2, as on DGX Spark |

Blockers 1–5 are `apply_sm86_patch.py`: anchored edits, idempotent, `.orig` copies kept, `--revert` to undo.

- **Not needed:** the expert GEMMs (the Humming library supports BF16 activations from sm_80 and JIT-compiles for the card), the attention kernel (Triton, fits sm_86's shared memory as written), NVFP4 rounding (software path), all-reduce (the model's fused NVLink-multicast collective is skipped off capability 9/10 and vLLM's own custom all-reduce takes over).
- **Not available with this port:** the fused all-reduce. The fp8 KV cache (the kernels in this build use Triton's `fp8e4nv`, sm_89+) is added by this fork's `patches/sm86-fp8kv.diff` ([FP8 KV cache](#fp8-kv-cache)); #69165 adds a software fp8 path upstream.

## Tuning

`patches/sm86-tune.diff`, applied after the port. A decode step without the drafter went from 8.1 ms to 6.95 ms (123 → 143 tok/s), and a step that verifies 7 drafted tokens from 14.9 ms to 13.0 ms. The reduced draft vocabulary then takes about 0.7 ms off every step with the drafter, and the last three rows are prefill: +13% at every depth above 8K, and +3% to +13% on prompts of 1.5K to 7K. Each row was measured on its own and passes the correctness gate ([BENCH.md](BENCH.md#tuning)).

On 2026-11-29 the kernels underneath were replaced with the second round of snailbrainx's Ampere kernels, with this repo's tuning kept on top, and the all-gathers between the two cards moved onto the NVLink pair (the rows from "Conv and mix" down). Together: prefill +9% at every depth, a step without the drafter 6.95 → 6.54 ms (143 → 152 tok/s), and a step with the drafter 0.6 to 0.8 ms shorter. The "Measured here" figures above that point are from the builds they went into ([BENCH.md](BENCH.md#second-round-ampere-kernels-and-an-nvlink-all-gather)).

| Change | Origin | Measured here |
|---|---|---|
| Small-matmul kernel for 1–16 rows in place of cuBLAS | snailbrainx; the tiles are fitted to sm_86's 99 KB of shared memory here | step 14.9 → 14.35 ms |
| Drafter's Markov fold on the same kernel | snailbrainx | → 14.25 ms |
| One launch for the q / k / v projections | snailbrainx | 14.9 → 14.5 ms on its own |
| Loop-controller kernels | snailbrainx | 14.9 → 14.3 ms on its own |
| Expert-GEMM kernel config for decode | here: sweep of 144 configs on a 3090 | 13.45 → 13.2 ms; without the drafter 7.8 → 7.4 ms |
| One-kernel expert alignment, single request only | snailbrainx; limited here to the sizes where its output is identical to the compiled op's | 13.2 → 13.0 ms; 7.4 → 7.1 ms |
| Draft length chosen per step from recent acceptance | here | against a fixed 7: prose +13%, chat +6%, code −1%, JSON −2% |
| 3 verified drafts when two or more requests run | a vLLM option, set in the compose file | +12% to +21% aggregate at 2–16 requests |
| Expert-GEMM kernel config for prefill | here | +2% prefill, bit-identical output |
| Long-prompt loop in the full-attention layers | snailbrainx | +1% prefill at 24K, +4% at 120K |
| Router matmul tile for decode (16 wide, 2 warps, 3 stages) | here: 8 configs | without the drafter 7.09 → 6.99 ms |
| Attention decode tile of 64 keys in place of 128 | here: 6 configs | → 6.95 ms; no change at depth |
| Full-attention prefill tile of 32 keys, 8 warps | here: 6 configs | +0.5% to +1% prefill at 24K–64K |
| Reduced draft vocabulary: the drafter scores the 24,576 likeliest token ids of each vocabulary half | here | step −0.65 to −0.72 ms with the drafter; greedy prose 172 → 182, chat 203 → 214, code 228 → 240, JSON 311 → 328 tok/s, same tokens per step |
| Conv-state cache backed only at the tail of each step, plus one block every 512 tokens | HyperInkling (the tail-only manager); the checkpoints are added here | KV pool at 2,048-token prefill chunks 223,030 → 391,858 tokens; decode and prefill unchanged |
| 8,192-token prefill chunks in place of 2,048 | a vLLM option, set in the compose file; it only fits with the row above | prefill 7,180 → 8,130 tok/s at 8K, 6,780 → 7,750 at 24K, 5,250 → 5,920 at 120K; KV pool 246,986 |
| The prefill expert-GEMM config at every batch above about 1,400 tokens, not only where the library already picked 64-row blocks, and 48-row blocks below about 3,600 | here: block sweeps at 12 batch sizes | prefill +13% at 1.7K tokens, +7% at 3K, +3% to +4% at 5K–7K, then +1.3% at 2K from the 48-row blocks; unchanged where chunks are full; bit-identical output |
| Conv and mix as one CUDA kernel in place of the Triton fallback | snailbrainx v3 | switched off: decode step +0.2 to +0.35 ms, prefill −2.6% |
| The hybrid loop blend | snailbrainx v3 | switched off: prefill −3.3% |
| The expert activation inside the first expert GEMM's epilogue | snailbrainx v3, a modified header of the expert-GEMM library | switched off: prefill −2.2%, and the KV pool is about 15,000 tokens larger |
| Rank-2 loop-controller messages | snailbrainx v3 | switched off: prefill −2.2% |
| Far keys of the full-attention layers through FlashInfer | snailbrainx v3 | switched off: prefill −0.8% at 8K to −2.6% at 64K, and the KV pool is about 7,700 tokens larger |
| Routing, expert alignment and drafter kernels in the same CUDA extension | snailbrainx v3; the alignment replaces the one-kernel row above | within noise one at a time |
| All-gathers over the NVLink pair in one kernel in place of NCCL | TheInfamousJrod; here the all-gather only, without enabling peer access to the other card | decode step −0.12 ms, no KV cost |
| The router tile and the 64-key decode attention tile, on the new kernels | here | without the drafter 6.63 → 6.54 ms |
| Step costs of the draft-length policy re-measured | here | 8.28 to 11.30 ms for 1 to 7 verified drafts |

`HyperInkling` is [Pento95/HyperInkling](https://github.com/Pento95/HyperInkling) (Apache-2.0), a single-card build. `snailbrainx` is [snailbrainx/inkling-2-mini-sm80](https://github.com/snailbrainx/inkling-2-mini-sm80) (Apache-2.0), tuned on an sm_80 card; v3 is its commit `bb08511`. Its tile sizes do not all run on a 3090 as published (sm_86 has 99 KB of shared memory), and its small-matmul tiles, once they fit, are within 1–2% of the best of 114 configs per weight shape measured here. `TheInfamousJrod` is [TheInfamousJrod/vllm-nvlink-pair-comm](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm) (Apache-2.0).

- **Switches:** `INKLING_SM86_TUNE` in the container's environment takes a comma list of `adaptive, dvocab, convtail, humming, router, tiles, nvlgather` and keeps only those. Without `convtail` the server only boots with `--max-num-batched-tokens 2048`. The adapted kernels are always on and have their own switches, `INKLING_SM80_NO_<NAME>=1` (the names are in [BENCH.md](BENCH.md#where-the-gain-comes-from)), so `INKLING_SM86_TUNE=none` no longer restores the untuned port.
- **What the new kernels cost:** the KV pool at the shipped flags is 226,563 tokens, 8% below the previous build's 246,986 and still above the 196,608 window. The epilogue activation and the FlashInfer path hold more memory at 8,192-token chunks; at 2,048-token chunks the pool is unchanged. The first request at each new batch size or prompt length waits about 3 s while kernels compile, once per cache directory. The build compiles two small CUDA extensions with the image's own `nvcc`.
- **Draft length:** the drafter always drafts 7 tokens. The scheduler verifies between 2 and 7 of them, from a running estimate of how often drafts survive. Unverified drafts are dropped, so the output distribution is unchanged. The step costs it weighs were measured on this rig; `INKLING_SM86_STEP_MS` replaces them for another one.
- **Reduced draft vocabulary:** every step with the drafter spent about 1.2 ms on full-vocabulary work for it: a second pass over the output head (0.54 ms), a vocabulary-sized projection for each of the 7 draft positions (0.46 ms) and 7 transfers of full-vocabulary logits between the cards (0.23 ms). The drafter now scores 24,576 token ids per vocabulary half, 24% of them.
  - **Output is unchanged in distribution.** The kept logits are written into a full-vocabulary row that is minus infinity elsewhere, so a draft is sampled from, and verified against, the same distribution, and the model still verifies with its full vocabulary. A token outside the set can never be drafted; the model produces it itself. Checked by the correctness gate and by 6,000 seeded continuations at temperature 1 against the previous build ([BENCH.md](BENCH.md#reduced-draft-vocabulary)).
  - **The ranking is English text and code** (`patches/draft_vocab_rank.json`: model output, wikitext-2, HellaSwag, a novel, Python and C source, configs and docs). It covers about 99% of held-out text of those kinds. For other languages the drafter would rarely be able to propose the right token: set `INKLING_SM86_DVOCAB=off`, or build a ranking with `tools/tune/build_draft_vocab.py` and point `INKLING_SM86_DVOCAB` at it. `INKLING_SM86_DVOCAB_K` sets the size.
  - **Cost:** the KV pool is 1.3% smaller.
- **Conv-state cache:** each of the 48 layer visits keeps the inputs of its 4-tap convolutions in a paged cache, 16 KB per token per card. vLLM backs it for every token in flight (two prefill chunks under async scheduling), which reserved 3.4 GiB per card for one request at 2,048-token chunks, more than a 196K request's attention KV, and left no room for larger chunks. A step only reads the state of the 3 tokens before it, so this build backs the tail of each step and skips the stores for the rest of a chunk.
  - **Output is unchanged:** resumed state is bit-identical to vLLM's layout under the same chunking ([BENCH.md](BENCH.md#prefix-reuse)).
  - **Prefix cache:** tail-only state on its own loses the reuse of a prefix shared by different conversations. One block every 512 tokens, with `--prefix-cache-retention-interval 512` in the compose file, restores it and makes it apply from the second request instead of the third. The checkpoints follow that flag: at 0 there are none.
  - **What 8,192-token chunks cost:** the pool is 226,563 tokens instead of about 383,000, and while one request prefills a long prompt the others get a batch of tokens about every 1.3 s instead of every 0.4 s (their rate during that prefill is 2 tok/s instead of 5; measured on the previous build). For the largest pool or the shortest pauses, set `--max-num-batched-tokens 2048`.
- **Tried, not adopted:** drafting only as many tokens as the scheduler will verify (shorter drafter blocks: prose and chat +2% to +4%, JSON −7%, because short blocks draft predictable text slightly worse), draft-length policies that react to the previous step (no better than the running estimate on a 12,000-step trace), a fixed draft of 4 (7 wins on predictable text), the other repo's expert-GEMM override (it does not launch on sm_86), its prefill tiles (no gain here), block verification (no gain), the draft-length policy for two or more requests (no gain), NCCL buffer, channel and NVLink chunk settings (no gain), a 16 MiB limit on vLLM's NVLink all-reduce so prefill chunks use it (no change), 16,384-token prefill chunks (2% over 8,192 for most of the KV pool), more splits of the decode attention at depth (no change on two cards), the software fp8 KV path from #69165 ([Long windows](#long-windows)), and the push all-reduce that comes with the NVLink all-gather (no faster than vLLM's own NVLink all-reduce in a decode step, within 1% on prefill). Numbers: [BENCH.md](BENCH.md#tried-not-adopted).

## How it compares

Other Ampere routes for this model, with the numbers their authors published as of 2026-11-22 02:50 UTC; the two-3090 rows were checked again on 2026-11-23 13:45 UTC, when more single-card routes existed than are listed here. This repo's figures are from the 2026-11-29 build, and the TheInfamousJrod row was added that day. Hardware, power limits, weights and prompts differ, so only the "same protocol" tables below are like for like. None of the other projects' figures were reproduced here.

| Project | Hardware | Weights | Decode, no drafter | With drafter | Prefill | Window |
|---|---|---|---|---|---|---|
| **This repo** | 2× RTX 3090, NVLink, 300 W | original | 152 | 195–339 | 6.4–8.8K | 196K; with other flags 426K with images and the drafter, 467K–590K text only |
| [agent2x0r/inkling2-sm86-kernels](https://github.com/agent2x0r/inkling2-sm86-kernels) (vLLM) | 2× RTX 3090, NVLink, 225 W | original | 115 | 136–210 | 4.9–5.7K | 65K |
| [lulakien/inkling2-mini-3090-recipe](https://github.com/lulakien/inkling2-mini-3090-recipe) (vLLM) | 2× RTX 3090, PCIe, 280 W | original experts; attention, head and drafter in INT8; needs the `gpu-unlock` kernel module for its prefill figures | 130 | 126–313; 129–323 at 350 W | 6.3–7.5K; 6.6–7.8K at 350 W | 262K |
| [tonyd2wild/Inkling-2-Mini-W4A16-RTX3090](https://github.com/tonyd2wild/Inkling-2-Mini-W4A16-RTX3090) (vLLM) | 2× RTX 3090, NVLink, 240 W | experts re-quantized to INT4 | 94 | 138 | 3.1K at 32K | 459K |
| [vllm#69165](https://github.com/vllm-project/vllm/pull/69165) (vLLM, merged 2026-11-27; figures from the PR) | 2× RTX 3090, PCIe | original | 96; 103 on its real prompts | 177 on its real prompts | not reported | 4K tested |
| [TheInfamousJrod/inkling2-sm86-lossless-tuning](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning) (vLLM) | 2× RTX 3090, NVLink, 280 W; its prefill figures need the `gpu-unlock` kernel module and clock offsets | original | not recorded here | not recorded here | 9.3–9.65K at 16K–32K | not recorded here |
| [snailbrainx/inkling-2-mini-sm80#1](https://github.com/snailbrainx/inkling-2-mini-sm80/pull/1) (vLLM, open PR on the project below) | 2× RTX 3090, no custom all-reduce | original; bf16 or FP8 E5M2 KV | not reported here | not reported here | not reported here | 409,600 with bf16 KV and the drafter; 1,048,576 with FP8 E5M2 KV and no drafter |
| [snailbrainx/inkling-2-mini-sm80](https://github.com/snailbrainx/inkling-2-mini-sm80) (vLLM) | 1× CMP 170HX (sm_80, 64 GB) | original | not reported | 162–289 | 3.9–7.3K | 262K |
| [Pento95/HyperInkling](https://github.com/Pento95/HyperInkling) (vLLM) | 1× RTX 3090 Ti, 350 W | experts re-quantized to INT4, attention and head to INT8; emulated fp8 KV | 135–136 | 150–295; about 490 copying a table | 5.5–6.1K | 262K |
| [MKRWW/inkling2-ampere](https://github.com/MKRWW/inkling2-ampere) (vLLM) | 1× RTX 3090 | original, or all-NVFP4 | 72 | not reported | 0.8K | 176–256K |
| [skyne98/inkling-ingine-3090](https://github.com/skyne98/inkling-ingine-3090) (own engine) | 1× RTX 3090, 350 W | original, abliterated; dense weights and KV in fp8 | 140 | 219–239 | 4.3–5.7K | 64–256K |
| [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) (own engine) | 1× RTX 3090 | UD-Q4_K_XL GGUF | 128 | 150–210 | 2.1–2.7K | 262–344K |
| [rafaelkupper/inkling-2-mini-ninfer-3090](https://github.com/rafaelkupper/inkling-2-mini-ninfer-3090) (own engine) | 1× RTX 3090 | UD-IQ4_XS GGUF | 126 with a 2-token draft | | not reported | 65K |
| [JoaFoschiatti/inkling-2-mini-rtx3090-sm86](https://github.com/JoaFoschiatti/inkling-2-mini-rtx3090-sm86) (llama.cpp fork) | 1× RTX 3090, 280 W | UD-Q4_K_XL GGUF | 122–126 | 194 at 32K | 2.3K | 128K |
| [ManyGlue0/InklingEngine](https://github.com/ManyGlue0/InklingEngine) (own engine) | 1× RTX 3090 | UD-Q4_K_XL GGUF, 6-bit KV | 113–135 | not reported | 4.4K at 2K | 262K |

**Same protocol as agent2x0r** (its prompts and parameters: 512 tokens out, temperature 0.6, low reasoning effort; re-implemented in `tools/tune/published_protocols.py`). Their cards were capped at 225 W, these at 300 W.

| | Theirs | Here |
|---|---|---|
| Decode without the drafter, 1K / 16K / 60K context | 115 / 110 / 99 | 148 / 142 / 127 |
| Decode with the drafter, 1K / 16K / 60K | 172 / 178 / 170 | 241 / 256 / 197 |
| Prefill, 4K / 16K / 60K | 5,575 / 5,709 / 4,954 | 8,083 / 8,251 / 7,328 |
| Code / math / prose / JSON, drafter on | 202 / 178 / 136 / 210 | 264 / 252 / 209 / 254 |
| Aggregate at 1 / 2 / 4 / 8 users, drafter on | 191 / 278 / 353 / 383 | 255 / 344 / 444 / 537 |

**Same protocol as HyperInkling** (its prompts: 768 tokens out, temperature 0.2 or 0.5, default reasoning; its `doc` category needs a file that is not in its repo and is left out). Its numbers are from one 3090 Ti running an INT4 re-quantization; these are two 3090s running the original weights. Its benchmark script has not changed since 2026-11-21, so both of its columns are on the prompts re-run here.

| | Theirs, 2026-11-21 | Theirs, 2026-11-22 | Here |
|---|---|---|---|
| Without the drafter | about 135 | 135–136 | 151–152 |
| Chat | about 145 | about 150 | 170 |
| Code | about 230 | about 220 | 265 |
| Structured output | about 310 | about 295 | 325 |
| Prose | about 145 | about 155 | 175 |

One run each, as in their protocol. With the drafter on, a single run moves by 10–30% with how many drafts the sampled text lets through: across builds and days the code row has read 226, 268, 270, 257, 269 and 265.

**Same protocol as lulakien** (its prompts: 1,500 tokens out, not streamed, temperature 0, low reasoning effort; prefill as it measures it, a one-token completion over random token ids). Its server is text only at 280 W over PCIe (it also publishes a 350 W run), with INT8 attention weights and the [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module, which its README says its prefill figures depend on. Here: stock cards, original weights, vision loaded. `tools/tune/more_protocols.py`.

| | Theirs | Here |
|---|---|---|
| Code / explanation / story, drafter on | 313 / 166 / 126; at 350 W 323 / 170 / 129 | 382 / 214 / 173 |
| Aggregate at 2 / 4 / 8 streams | 260 / 339 / 445 | 362 / 455 / 728 |
| Without the drafter (here on other prompts; it is flat across prompts) | 130 | 152 |
| Prefill at 2K / 16K / 64K | 7,480 / 7,140 / 6,280; at 350 W 7,840 / 7,480 / 6,620 | 7,787–7,856 / 8,258–8,259 / 7,129–7,130 |

**Same prompts as ingine** (512 tokens out, greedy, three runs, rate after the first token). Its reasoning-effort setting is not published; these are at the template default, and at low effort the two rows are 304 and 308. Its 140 tok/s without a drafter is on short prompts (its "32K" is the window setting), so the comparable figure here is 152. The code row read 278–280 on the previous build: each step is shorter now, but this build's text on that one prompt lets fewer drafted tokens through.

| | Theirs | Here |
|---|---|---|
| Chat | 235–239 | 258–263 |
| Code | 219–224 | 245–246 |
| Without a drafter (here on other prompts) | 140 | 152 |
| Without a drafter, after a 100K prompt (here 120K, other text) | 105 | 112 |

Where this build is ahead:

- **lulakien's, ingine's and HyperInkling's own prompts:** every decode and concurrency row above.
- **The other NVLink dual-3090 port:** every row of agent2x0r's protocol, above.
- **Decode without a drafter:** 152 tok/s against 72–140 for every project that publishes one.
- **Prefill on lulakien's protocol:** 7,787–7,856 tok/s at 2K, 8,258 at 16K and 7,129 at 64K, against its 7,480 / 7,140 / 6,280 at 280 W and 7,840 / 7,480 / 6,620 at 350 W with the kernel module. snailbrainx reported 7,264 / 6,802 at 8K / 32K on its sm_80 card; here 8,790–8,860 at 8K and 8,090–8,200 at 32K on other prompts.
- **Window on a bf16 KV cache:** 425,984 with images and the drafter, 466,944 text only with the drafter, 589,824 without it ([Long windows](#long-windows); filled on the previous build, booted on this one), against 409,600 (the snailbrainx PR, text only with the drafter) and tonyd2wild's 458,752 on INT4 experts.
- **Many requests at once** (previous build; not re-run): with `--max-num-seqs 64`, 1,167 tok/s at 16 requests, 1,634 at 32 and 2,058 at 64 with the drafter (2,114 at 64 without it), on this repo's mixed prompts. vllm#69165 reports 663 at 16 and 781 at 64 with the drafter and 1,144 at 64 without, on its own prompts at a 4K window.
- **Several requests at once, among the dual-3090 routes:** 783–812 tok/s at 8 mixed requests, against 445 for lulakien and 383 for agent2x0r. Against snailbrainx's 8-user figures an earlier build was level on code and prose (762 and 726 here, 748 and 683 there).

Where someone else reports more, as of 2026-11-29:

- **Prefill, with a kernel module and clock offsets:** TheInfamousJrod/inkling2-sm86-lossless-tuning reports 9,300–9,650 tok/s at 16K–32K on two 3090s at 280 W, with the `gpu-unlock` kernel module and clock offsets. Here 8,250 at 16K and 7,850–8,200 at 32K–33K on stock cards; its figures are about 15% above these. Not reproduced here: this repo makes no changes to the cards.
- **Very repetitive output, partly:** HyperInkling reported about 490 tok/s copying a table out of a long document; its filler text is not published, so that was not re-run. snailbrainx reports 289 tok/s on lists and 1,243 across 8 users without publishing its prompts; on a list task of this repo's own (`tools/tune/lists_bench.py`, greedy, no reasoning) the previous build gave 476–486 and 1,481, which is not a like-for-like comparison.
- **Window with a quantized KV cache:** the snailbrainx PR reports the model's native 1,048,576 on two 3090s with an FP8 E5M2 KV cache and no drafter. Not offered here: this build keeps the bf16 cache.

The builds that are ahead on a row re-quantize the dense weights or the KV cache, or use a kernel module that changes the cards' firmware state together with clock offsets. This one serves the checkpoint as released, bf16 KV, stock cards at 300 W.

## Long windows

The shipped config loads the vision tower and the drafter, prefills in 8,192-token chunks and serves 196,608 tokens. The same image serves longer windows on the bf16 cache with smaller chunks, and longer again text only. Each row is a change to the flags in `docker-compose.yml`, plus `--max-num-seqs 4`. The fills (prompt, facts, prefill, time to first token) were measured on the previous build with a retrieval prompt, except the first row; the last column is the pool the current build boots with ([BENCH.md](BENCH.md#long-windows)).

| Mode | Flags changed | KV pool when filled | Window | Prompt | Facts found | Prefill tok/s | To first token | KV pool, current build |
|---|---|---|---|---|---|---|---|---|
| As shipped | | 226,563 | 196,608 | 190,178 | 5 / 5 on a boot without the drafter; as shipped the same depth was filled three times | 5,413 | 35 s | 226,563 |
| Images, drafter | `--max-model-len 262144` | 281,123 | 262,144 | 250,180 | 5 / 5 | 4,496 | 56 s | not booted: the pool at 8,192-token chunks is about 20,000 tokens smaller on this build, so this window may no longer fit at that chunk size |
| Images, drafter, small chunks | `--max-num-batched-tokens 2048`, `--max-model-len 425984` | 436,045 | 425,984 | 415,174 | 5 / 5 | 3,003 | 138 s | 435,125 |
| Text only, drafter | the same chunks, `--limit-mm-per-prompt '{"image":0}'`, `--gpu-memory-utilization 0.95`, `--max-model-len 466944` | 471,527 | 466,944 | 456,176 | 5 / 5 in two fills; a third ran to the token cap without answering | 2,842 | 161 s | 469,670 |
| Text only, no drafter | the same chunks, `--limit-mm-per-prompt '{"image":0}'`, no `--speculative-config`, `--gpu-memory-utilization 0.97`, `--max-model-len 589824` | 607,708 | 589,824 | 578,175 | 5 / 5 | 2,433 | 238 s | 608,665 |

- **Not the default** because the long modes give up prefill speed (2,048-token chunks), then images, then the drafter, and a full window takes minutes to prefill.
- **Decode at these depths** (previous build): 56 tok/s without the drafter after the 578K prompt. With the drafter 127–239 on these short, predictable answers; on plain prose about 134 at 190K on the current build, and less beyond.
- **Before the conv-state change** the text-only ceilings were 262,144 with the drafter and 368,640 without ([BENCH.md](BENCH.md#long-windows-1)).
- **Software fp8 KV cache** (the approach of #69165, tried on an earlier build without the drafter): the pool grew to 374,234 tokens with the vision tower loaded and retrieval stayed 5 / 5 to 120K, but prefill fell from 7,100 to 2,306 tok/s at 8K and decode from 143 to 123 tok/s. Not adopted in `sm86-tune.diff`. This fork's `sm86-fp8kv.diff` keeps the tuned attention kernel and costs much less ([FP8 KV cache](#fp8-kv-cache)).

## FP8 KV cache

`patches/sm86-fp8kv.diff`, applied after the tuning patch. It is used only with `--kv-cache-dtype fp8` added to the command in `docker-compose.yml`; without it the server runs the bf16 cache as before and reaches none of the changed lines.

- **How:** the image allows an fp8 cache only on SM12x, because its kernels convert E4M3 with `cvt` instructions from sm_89 and Triton has no fp8 pointer type below that. Here the cache is passed as bytes. The attention prologue encodes unit-scale E4M3 in integer maths (round to nearest even, saturating at 448), and the tuned attention kernel decodes it exactly: the 7 exponent and mantissa bits shift into an fp32 word, which is scaled by 2^120. The decoder matches all 256 codes bit for bit on the GPU. The DSpark draft keeps a bf16 cache.
- **Conv-state manager:** with an fp8 target cache next to the bf16 draft cache, the attention pages hold 128 tokens, not 64, and prefix hits land on 128. The tuning patch's manager sized its tail for 64 and refused to boot (`conv-state tails shorter than the prefix-hit alignment`). This patch sizes the tail for 128 under fp8.
- **Where it was measured:** a different pair than the rest of this file, 2× RTX 3090 **without** an NVLink bridge (PCIe; `--disable-custom-all-reduce`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`). bf16 was measured on the same pair with the same flags for each comparison. The depth prompts are `tools/vbench.py` on vLLM's Python source, not War and Peace, so the depth rows below compare with each other and not with the prose rows above.

Shipped flags (`--max-model-len 196608`, 8,192-token chunks, `--max-num-seqs 8`, `--gpu-memory-utilization 0.92`, images and drafter on), one boot each:

| | bf16 | fp8 |
|---|---|---|
| KV pool | 243,795 | 416,866 (1.71×) |
| Prefill / decode at 24K | 5,557 / 420 tok/s | 5,614 / 437 tok/s |
| Prefill / decode at 120K | 4,869 / 366 tok/s | 4,317 / 365 tok/s |
| Decode on 8 short prompts, greedy, 512 tokens, mean | 221 tok/s | 218 tok/s |
| Facts found at 24K / 120K | 5 / 5, 5 / 5 | 5 / 5, 5 / 5 |

Long window, the "Images, drafter, small chunks" row of [Long windows](#long-windows) (`--max-num-batched-tokens 2048`, `--max-num-seqs 4`, `--gpu-memory-utilization 0.92`, images and drafter on), booted on the same pair:

| | bf16 | fp8 |
|---|---|---|
| `--max-model-len` | 425,984 | 737,280 |
| KV pool | 431,446 | 776,647 (1.80×) |

The fp8 window booted but was not filled with a prompt of that length. A request for the native 1,048,576 fails vLLM's second memory check, after warmup, even at 0.93; the early estimate in that error is too high, so read the pool of a boot that completes.

Correctness:

- **`tools/tune/gate.py check`**, against a long reference collected on the bf16 server:
  - Check 1 fails narrowly. The reference token is rank 1 for 0.9772 of short-prefill positions, against a threshold of 0.98 (bf16 on the same pair: 0.9837).
  - Checks 2–4 pass. Decode against prefill is 0.9831 short and 0.9870 at depth. On the 16,000-token long prefill, top-1 matches 0.9816 of positions, the p95 logprob gap is 0.235 (threshold 0.25), and the NLL is 0.5484 against 0.5463.
  - The gate is built to catch tunings that should not move the numbers at all; rounding K and V to E4M3 does move them.
- **GSM8K-200**, concurrency 8, one run each: fp8 192 / 200 with 4 at the token cap, bf16 195 / 200 with 1.
- **Conv-state cache under fp8:** `tools/tune/prefix_reuse.py exact`, comparing this build against `INKLING_SM86_TUNE` without `convtail` (vLLM's layout), both with 2,048-token chunks and `--no-async-scheduling`. All 9 requests give the same first token with a top-5 logprob gap of 0.0000, at `--prefix-cache-retention-interval` 0 and 512.
- **`prefix_reuse.py shared`:** same as the bf16 build ([BENCH.md](BENCH.md#prefix-reuse)) on every row, except the follow-up turn: 11,392 tokens from the cache instead of 11,456, because hits land on 128-token blocks.

What it costs:

- **Prefill:** 11% at 120K, from the byte decode in the attention kernel. It is unchanged at 24K, and so is decode.
- **Accuracy:** a small loss, shown by the long-prefill NLL above; GSM8K-200 cannot separate it from run-to-run noise.
- **KV groups:** with an fp8 target cache and a bf16 draft cache the pages differ in size, so vLLM's planner gives every layer its own KV group (99 groups instead of 13). It runs; the block tables are larger. vllm#69486 gives the draft an fp8 cache on Hopper.

### On the November 29 build

The patch was regenerated against the November 29 tuning diff; its 12 edits apply there unchanged. The kernels added on November 29 that read or write the KV cache are limited to a bf16 cache: the FlashInfer far-key prefill, the local-window prefill kernel, and the CUDA conv/mix and drafter kernels. Under fp8 those layers run the Triton kernels this patch changes, so fp8 prefill does not get the FlashInfer gain. The NVLink all-gather runs only next to vLLM's custom all-reduce, so it stays off on the PCIe pair (`--disable-custom-all-reduce`), and `INKLING_SM86_TUNE` there lists the other switches.

Both builds were measured with fp8 on the PCIe pair, on the same day and with the same flags: `--max-model-len 737280`, 2,048-token chunks, `--max-num-seqs 4`, `--gpu-memory-utilization 0.92`, retention 512, and DSpark with the `[[1,1,7],[2,16,3]]` schedule. The model was a fine-tune of Inkling 2 Mini with the same architecture. Rows with several runs give the mean.

| fp8, PCIe pair | November 23 build | November 29 build |
|---|---|---|
| KV pool | 776,647 | 779,462 |
| Decode on 8 short prompts, greedy, 512 tokens, mean of 3 runs | 221.8 tok/s | 233.9 tok/s |
| Greedy code / prose / JSON, 3 runs | 220 / 183 / 280 tok/s | 226 / 199 / 267 tok/s |
| Prefill / decode at 24K | 4,869 / 371 tok/s | 5,471 / 379 tok/s |
| Prefill / decode at 120K | 3,863 / 370 tok/s | 4,257 / 352 tok/s |
| Facts found at 24K / 120K | 5 / 5, 5 / 5 | 5 / 5, 5 / 5 |
| GSM8K-200, concurrency 4 | 194 | 195 |

The first request at each new batch size or prompt length waits 1 to 3 s while kernels compile, once per cache directory. Greedy output is the same as the November 23 build's for the first 188 tokens of a 29K-token prompt and then differs, because the kernels are not bit-identical.

## Serving notes

- **Reasoning effort:** send `reasoning_effort`, or `chat_template_kwargs: {"reasoning_effort": "low"}`. Levels are `none`, `minimal`, `low`, `medium`, `high`, `xhigh`; the template default is `high`. `none` still reasons.
- **Cap `max_tokens`.** The model can loop in its reasoning until the cap: 1 of 200 GSM8K questions here.
- **Images:** up to 3584×3584 px (8,168 image tokens). Larger ones get an HTTP 400; downscale on the client.
- **`--max-num-batched-tokens` is 8192.** It is the prefill chunk and the image ceiling. 2048 gives a larger KV pool (about 383,000 tokens) and shorter pauses for other streams during a long prefill, at about 13% less prefill ([Tuning](#tuning)).
- **`--prefix-cache-retention-interval 512`** lets a request reuse a prefix it shares with an earlier, different conversation, up to the last multiple of 512 tokens.
- **Output:** reasoning arrives in `reasoning`; tool calls use the `inkling` parser.
- **Drafter:** on in the compose file, 7 drafted tokens. The `num_speculative_tokens_per_batch_size` entry verifies 7 for one request and 3 for two or more. Delete the two speculative-config lines to turn the drafter off.
- **Concurrency:** `--max-num-seqs 8`. With `--max-num-seqs 64`, and the draft schedule's upper bound raised to match (`[[1,1,7],[2,64,3]]`), the previous build's aggregate was 1,167 tok/s at 16 requests, 1,634 at 32 and 2,058 at 64, with a KV pool of 200,397 tokens (not re-run on this build, where the pool will be smaller). The per-step draft length applies to one request at a time; with two or more it is the fixed 3, which measured as fast and looped less on GSM8K.

## Other setups

Only the first two rows were run.

| Setup | Status | Notes |
|---|---|---|
| 2× RTX 3090, NVLink, TP2 | measured | `docker-compose.yml` as shipped |
| 1× RTX 3090, TP1 | measured on the untuned port, not practical | text only, no drafter: 17.64 GiB of weights, KV pool 8,639 tokens, 95 tok/s. Flags: `--tensor-parallel-size 1 --max-model-len 8192 --max-num-batched-tokens 1024 --max-num-seqs 2 --gpu-memory-utilization 0.95 --limit-mm-per-prompt '{"image":0}'`, no `--speculative-config` |
| 2× 24 GB sm_86 without NVLink | not tested | the compose file assumes a bridge (custom all-reduce on, and the all-gather that goes with it). With `--disable-custom-all-reduce` both fall back to NCCL. #69165 reports 96 tok/s on two bridgeless 3090s with its own patch set |
| 1× 48 GB sm_86 (RTX A6000) at TP1 | not tested | at TP1 the weights take 17.64 GiB, so the window should be large |
| sm_80 (A100, CMP 170HX), sm_89 (RTX 40-series, L4) | not tested | the port's patches gate on capability major 8, and the CUDA extension is built as sm_80 code, so these take the same paths. The expert-GEMM configs and the fitted small-matmul tiles apply on sm_86 only; the draft-length cost table is this rig's |

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | official image by digest + `install_sm86_kernels.py` + `apply_sm86_patch.py` + `patches/sm86-tune.diff`, then compiles the two CUDA extensions with the image's own `nvcc`; each step fails the build on any mismatch |
| `docker-compose.yml` | the serving config, commented flag by flag |
| `install_sm86_kernels.py` | blocker 0: downloads the general-architecture wheel (sha256-pinned) and replaces the two libraries |
| `apply_sm86_patch.py` | blockers 1–5 |
| `patches/sm86-tune.diff` | the tuning: 23 files, among them the adapted Ampere kernels and their wrappers, the NVLink all-gather, the scheduler hook and the draft-length policy |
| `csrc/` | the CUDA extension behind the conv/mix, routing, loop-controller and drafter kernels, unmodified from snailbrainx/inkling-2-mini-sm80; compiled by the Dockerfile |
| `patches/draft_vocab_rank.json` | the token ranking the reduced draft vocabulary reads |
| `patches/sm86-fp8kv.diff` | this fork: the fp8 KV cache on sm_8x, used only with `--kv-cache-dtype fp8` ([FP8 KV cache](#fp8-kv-cache)) |
| `tools/preflight.py` | can this image's kernels run on the card at all: compiled kernels, patched Triton, capability helpers |
| `tools/vbench.py` | decode / prefill / retrieval bench |
| `tools/gsm8k_eval.py`, `tools/image_sweep.py` | GSM8K with vLLM's chat protocol; image-shape sweep |
| `tools/tf_probe.py` | token-level agreement between two servers, and a passage-NLL sanity check |
| `tools/tune/` | what the tuning was measured with: step bench, correctness gate, kernel microbenchmarks, profiler summary, concurrency bench, the two published protocols ([README](tools/tune/README.md)) |
| `tools/widen_test_gates.py`, `tools/tests/conftest.py`, `tools/humming_seedcheck.py` | run upstream's unit tests on sm_8x |
| `tools/fetch_rootfs.sh`, `tools/vrun.sh`, `tools/serve.sh` | run the image without storing it in Docker (unpack to a directory, bind-mount over a small CUDA base). How the port was developed while the Docker root was full. Library paths are for an Arch host; not needed to use the port |
| `bench-results/` | CSVs behind BENCH.md, with a column dictionary; `bench-results/tuning/` for the tuned build |

## How it was checked

A boot is not evidence. Each stage had to pass before the next.

| Stage | Proof | Result |
|---|---|---|
| 0 Preflight | compiled kernels execute; a Triton kernel with `gdc_wait` + `launch_pdl` compiles and runs on sm_86 | pass (after the kernel swap) |
| 1 Kernels, one 3090 | upstream unit tests: core ops, attention, expert layers | pass on everything this path uses; remaining failures are fp8-only kernels |
| 2 Tiny looped model | decode matches prefill, generation with and without the drafter | pass |
| 3 One card, real checkpoint | loads in 17.64 GiB, 95 tok/s, passage NLL 1.77 | pass |
| 4 Two cards | boots in 41 s, custom all-reduce over NVLink, 122 tok/s | pass |
| 5 Correctness | passage NLL; TP2 vs TP1 teacher-forced; GSM8K-200; retrieval to 120K | pass |
| 6 Drafter | DSpark, 7 tokens, probabilistic | works; GSM8K 96.5% vs 98.0% (n.s.) |
| 7 Vision | image sweep | pass to ~2080 px |
| 8 Packaged image | `docker compose build`, boot from the compose file, re-run the checks | pass |
| 9 Tuned image | every tuning A/B'd on its own; built image compared file by file with the tested tree; booted from the compose file | against the one-card reference the top token agrees at 98.4% of positions, median \|Δ logprob\| 0.0015 (untuned 98.8%, 0.0012); decode agrees with prefill at 99.0% (untuned 98.6%) and at 12K depth 98.1% (untuned 98.1%); GSM8K-200 98.0%; retrieval 5 / 5 to 120K; images and a tool call pass |
| 10 Current image (2026-11-29) | the merged tree gated before packaging; built image compared file by file with the tested tree (4,664 files); booted from the compose file and the suite re-run | against the one-card reference the top token agrees at 98.8% of positions, median \|Δ logprob\| 0.0015; decode agrees with prefill at 98.4%, and at 12K depth 99.0%; a 16K prefill has the same top token as the previous build at 97.9% of positions; GSM8K-200 97.0% (previous build the same morning 97.5%); retrieval 5 / 5 to 190K; images and a tool call pass |

Stages 1–7 ran on the untuned port. Upstream's unit tests were not re-run on the tuned trees.

To check a build on your own cards:

```bash
# kernels (one GPU, no model needed)
docker run --rm --gpus '"device=0"' -v $PWD/tools:/work --entrypoint python3 \
    inkling-2-mini-vllm-2x3090:g7cb5dae22-tune4 /work/preflight.py

# against the running server
tools/tf_probe.py nll http://localhost:8000                # about 1.77 nats/token; a broken forward pass sits far above 3
tools/tf_probe.py compare http://localhost:8000 bench-results/tf_reference_tp1.json
tools/gsm8k_eval.py "my box" -n 200 --concurrency 4 --csv /tmp/gsm8k.csv
tools/image_sweep.py "my box" --csv /tmp/images.csv
tools/vbench.py "my box" http://localhost:8000 /tmp/runs.csv --depth-tokens 8000 24000 --corpus-dir <any source tree>
tools/tune/bench_step.py "my box" /tmp/steps.jsonl         # ms per decode step, the number to tune on
```

### Upstream unit tests

Run on one card with no server on it.

1. Make a directory `work/` holding `tests/models/inkling2/` and `tests/v1/e2e/spec_decode/utils.py` from vLLM at `fc144315` (the head of #69028 when this was done), empty `__init__.py` files under `tests/v1/`, and `tools/tests/conftest.py` as `work/tests/conftest.py`.
2. `python3 tools/widen_test_gates.py work` (anchored; fails if the tests have changed).
3. Per file:

```bash
docker run --rm --gpus '"device=0"' --ipc host -v $PWD/work:/work -w /work \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 --entrypoint python3 \
    inkling-2-mini-vllm-2x3090:g7cb5dae22-tune4 -m pytest tests/models/inkling2/test_core_ops.py -q -p no:cacheprovider
```

Results on the untuned port: [BENCH.md](BENCH.md#unit-tests).

## Open items

| Item | Why it matters |
|---|---|
| Upstream's unit tests on the tuned tree | the tuning was gated end to end, not by the unit tests |
| The merged upstream path (#69165) on this rig | NVLink, the drafter and vision are outside what that PR reports. Only its software fp8 KV path was tried here ([Long windows](#long-windows)) |
| The drafter's fixed cost | a step with one verified draft costs 8.3 ms against 6.5 with none. The drafter still drafts all 7 when few are verified |
| The draft-length policy | it trails the best fixed draft count for a workload by about 2% to 5% on 512-token runs ([BENCH.md](BENCH.md#step-cost-by-verified-drafts)) |
| Prefill all-reduce | 11.5% of prefill was NCCL all-reduce on the previous build, 96 per 2,048-token chunk. Moving those to vLLM's own NVLink kernel (limit raised to 16 MiB) changed nothing, a push all-reduce over the NVLink pair is within 1%, and larger chunks do not boot |
| Prefill above 300 W | both cards sit at the cap for the whole prefill. Not tried higher |
| Reasoning loops against draft length, on the full GSM8K (1,319) | across six runs of the first 200, the two runs that verified up to 7 drafts had 3 questions loop to the token cap and the four runs with 3 or none had 1 ([BENCH.md](BENCH.md#reasoning-loops-and-draft-length)). Too few to call |
| Sustained use near the end of the window | the shipped config was filled to 190K five times and the text-only modes close to their windows once each; none was run for long |
| Sustained serving | only short runs so far |
| Not re-run on the current build | prefix reuse, a stream beside a cold prefill, the rows at `--max-num-seqs 64`, fills of the long windows, and the 262,144 window at 8,192-token chunks |
