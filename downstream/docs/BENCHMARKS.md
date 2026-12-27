# Tundra benchmarks

## At a Glance

**RTX 3090, 24 GB per card.** Both rates are in tokens per second.
Prefill (PP) measures prompt processing. Decode (TG) measures generation.
Pairs read **prose / code**. A dash means no verified measurement.

| Model | Quant | GPUs | Speculation | Prefill | Decode |
| --- | --- | ---: | --- | ---: | ---: |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | IQ3_XXS | 1 | DFlash-2 | 3098 | 240 / 359 |
| [Qwen3.8-Flash-Next](#qwen38-flash-next) | UD-IQ4_XS | 4 | DFlash-2 | 3729 / 3841 | 128 / 165 |
| [Hy4.1-Flash](#hy41-flash) | IQ2_S | 4 | DFly2.1 | 2151 | 188 |
| [Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b) | IQ3_XXS | 1 | DFlash-2 | 1726 | 421 |
| [Inkling-2-Mini](#inkling-2-mini) | IQ2_S | 1 | DSpark | - | 158 / 165 |
| [Mistral-5-Nano](#mistral-5-nano) | MXFP4 | 1 | MTP | 78 | 104 |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash) | IQ2_XXS | - | - | - | - |

Hy4.1 and Glimmer report code generation. Nano used a 24-token prompt.
Prompt lengths and tasks vary by model. Select a model for the test conditions.

## Qwen4-35B-A3B

All experts fit on one GPU. Choose DFlash-2 for generation or turn it off
for the fastest prompt processing. Both modes use GSQ-RCO IQ3_XXS.

| Priority | Draft | Prefill 2K | Prose | Code |
| --- | --- | ---: | ---: | ---: |
| Decode | DFlash-2 Q4_0 | 3098 | 239.7 | 358.8 |
| Prefill | Off | 3713 | 187.5 | 189.0 |

Medians of four runs at 300 W. Decode used 36 input and 256 output
tokens. The separate prefill test used 2048 input tokens.

## Qwen3.8-Flash-Next

**Two cards** deliver 96% of the four-card code rate. Three nearly
match four on both decode tasks. Four give the fastest prefill.

| GPUs | Prose PP | Code PP | Prose TG | Code TG |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2477.6 | 2695.3 | 97.7 | 122.3 |
| 2 | 2858.7 | 2944.6 | 125.8 | 158.8 |
| 3 | 3655.8 | 3764.0 | 127.8 | 164.8 |
| 4 | 3729.1 | 3840.7 | 127.7 | 165.2 |

The v0.1.0 `flash_next` runner (SHA-256 prefix `7022b5a16849`) used Unsloth UD-IQ4_XS (`d962012`)
with automatic layer splits. The [quickstart](../../README.md#models) uses a different pack.
Each rate is the median of three fresh 16K prompts per task after warmup.
The tasks were a database essay and a Python LRU cache, each with
512 greedy output tokens, thinking off and no prefix reuse.
Generated text varied across runs, which affects draft acceptance.

The 262,144-token window used INT8 KV, automatic expert caching in VRAM,
RAM for the remaining experts and direct NVMe reads for the n-gram table.
DFlash-2 used a six-token window, confidence 0.5 and the Cyrillic draft
vocabulary. The mix-r1 vector ran at 1.0 on layers 1-47.

## Hy4.1-Flash

Use native tensor parallelism (TP) with DFly2.1 and NVMe Engram.
The fastest short-code pack depends on the number of cards.

| GPUs | Pack | Prefill 32K | Code | Decode 256K |
| ---: | --- | ---: | ---: | ---: |
| 2 | XS 8GB | 1035 | 132.6 | 120.1 |
| 4 | S (IQ2_S) | 2151 | 188.4 | 147.0 |

Build `e0a4b2e64`, 300 W per card. The short code prompt used 129 tokens.
On four cards, Russian prose reached 63.2 tok/s.

## Muse-Glimmer-1.5-30B

One GPU, GSQ-RCO IQ3_XXS and a Q4_K DFlash-2 draft.
The code prompt was unusually predictable, with 2183 uncached input
tokens and 128 output tokens.

| Limit | Runs | Prefill | Decode | Statistic |
| --- | ---: | ---: | ---: | --- |
| 300 W | 2 | 1726 | 420.9 | Median |
| 350 W | 2 | 1838-1845 | 450.1-455.1 | Range |

The two power limits used different Tundra builds. The 350 W range
includes both runs.

## Inkling-2-Mini

Use DSpark Q8_0 with either GSQ-RCO pack on one card.
IQ2_S gave the fastest decode on both tasks.

| Quant | GPUs | Draft | Prose | Code |
| --- | ---: | --- | ---: | ---: |
| IQ2_S | 1 | DSpark | 157.9 | 165.2 |
| IQ3_XXS | 1 | DSpark | 151.4 | 155.6 |

The warm engine generated 160 tokens from 51 prose or 49 code tokens.
Decode counts the 159 steps after the first token.

## Mistral-5-Nano

The packaged MXFP4 runner used one GPU plus RAM and 203 expert slots.
Explicit MTP gave the fastest decode. Auto gave the fastest prefill.

| Mode | Input | Output | Prefill | Decode |
| --- | ---: | ---: | ---: | ---: |
| MTP | 24 | 400 | 77.6 | 103.7 |
| Auto (off) | 24 | 400 | 79.7 | 96.0 |

MTP accepted 250 of 447 proposed tokens in this run.

## DeepSeek-V4.1-Flash

The 1214 IQ2_XXS profile streams experts from NVMe and uses a separate
Engram table. Full-model prefill and decode remain unmeasured.
Only the Q8 matrix-vector and Engram read checks ran.

## Run a model

Follow the [model setup](../../README.md#models) to prepare a profile.
For example, start Qwen4 with the Linux package.

```sh
bin/tundra serve --config qwen4.json
```

## Test conditions

These Linux measurements span Tundra development and release builds.
Engine timings exclude loading and HTTP. The Flash-Next test used an
EPYC 7642, 512 GB DDR4, Ubuntu 22.04, CUDA 12.8, driver 610.43.02
and a 300 W limit per GPU. See the [hardware guide](HARDWARE.md).

### SpillGate and CUPTI

The [build checks](BUILDING.md) recorded zero spill loads or stores
across 35,207 launches of 353 Tundra kernels. The trace excluded Inkling.
