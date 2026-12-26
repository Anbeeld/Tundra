# Single RTX 3090 benchmarks

[Overview](../../README.md) · [Building](BUILDING.md) · [Hardware](HARDWARE.md)

All runs used one RTX 3090. PP measures prompt processing and TG measures
token generation, both in tokens per second. Rates exclude model loading
and HTTP overhead. The host was shared with other jobs. Power figures are
board limits, not measured energy consumption.

## Single RTX 3090 results at 300 W

Compare rows within a model. Qwen4 has matched stock Strata v0.2.43 runs.
Glimmer and Nano compare two modes of shuntmod. The recorded SHA-256 prefixes
identify the binaries used for these runs. They are `e9c5a5be71fe` for Qwen4,
`60c58574e7a6` for Glimmer SM86 and `586780ea8915` for Nano SM86.

### Qwen4-35B-A3B

GSQ-RCO IQ3_XXS target, optional DFlash-2 Q4_0 draft. Medians of four
repeats. The prose and code requests each used 36 input and 256 output
tokens. The 2,048-token prefill test generated two tokens. PP and TG use
the engine's reported times. Base ran in separate sessions. The DFlash-2
pair ran stock first, then shuntmod.

| Mode | Build | PP2048 | TG prose | TG code | IDs vs stock in same mode |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | Strata v0.2.43 | 3589.94 | 181.05 | 189.55 | Reference |
| Base | shuntmod | 3713.17 | 187.54 | 189.04 | 2056/2056 |
| DFlash-2 | Strata v0.2.43 | 3369.67 | 234.60 | 345.60 | Reference |
| DFlash-2 | shuntmod | 3098.40 | 239.67 | 358.82 | 2056/2056 |

DFlash-2 improved both decode rates over stock and lost 8.05% on PP2048.
Base code decode was slightly slower than stock. With DFlash-2, KL from
stock to shuntmod averaged 0.00001292 over the first-token distributions
of three prompts (maximum 0.00003875). No Base KL was measured.

- **Mode differences.** Within each build, Base and DFlash-2 agreed on
  54/256 prose IDs, 84/256 code IDs and 2/2 IDs for the long prompt.
  Comparing builds in the same mode is a different test.
- **Vision.** With one encoder, CUDA 11 versus CUDA 12.8 produced image
  KL 0.45094. Relinking stock with CUDA 12.8 gave **KL = 0** and
  byte-identical logits across all nine arrays in that comparison.
- **IQ4_XS.** The `mmvq_il_parity` test reports the same 133 failures
  on stock v0.2.43 and shuntmod. This remains a known limitation.

### Muse Glimmer 1.5 30B

GSQ-RCO IQ3_XXS GGUF with Q4_K DFlash-2, one GPU, a16, FP32 wire.
The `P1_code` prompt had 2,183 uncached input tokens and 128 output IDs.
Serial mode kept the draft loaded but made no proposals. Graph mode used
12 draft rounds versus 127 serial steps. PP uses prompt length divided by
`pp_s` and TG uses the runner's `tok_s`. Each limit had its own run.

| Limit | Mode | PP | TG | IDs vs first serial |
| --- | --- | ---: | ---: | ---: |
| 300 W | Serial, median | 1761.62 | 61.75 | Reference |
| 300 W | DFlash-2, median | 1726.43 | **420.85** | 128/128 |
| 350 W | Serial, first | 1894.55 | 63.14 | Reference |
| 350 W | DFlash-2, first | 1844.72 | 450.08 | 128/128 |
| 350 W | DFlash-2, second | 1838.13 | **455.11** | 128/128 |
| 350 W | Serial, second | 1864.23 | 62.99 | 128/128 |

At 300 W the order was serial, graph, graph, serial. Individual PP rates
were 1774.54, 1732.10, 1720.75 and 1748.69. TG was 61.8918, 420.102,
421.594 and 61.6066. The 350 W rows came from an earlier SM86 build.
Within each power limit the ratio of median TG rates was **6.8x** at
300 W and **7.2x** at 350 W. The 455.11 figure is a single run.
This code prompt was unusually predictable. The ratios do not estimate
performance on arbitrary prompts or a speedup over stock Strata.

For the target alone, teacher forcing used the final 1,800 positions
after a 383-token prefix. The independent ggoracle reference used the
same quantized GGUF weights. FP32 logits and FP64 normalization gave
mean KL from reference to target **0.005524**, p95 0.0208021, maximum
1.2938233 and 1,775/1,800 matching top choices. Only the mean passed
0.01. The 128 generated ID comparisons above are a separate check.

### Mistral 5 NemoChonk Nano

MXFP4, dense q6all, 8,704 context, 196 expert slots per layer, eight
CPU threads, stable split and a frozen cache. One request per mode and
input length. PP uses all input tokens. TG counts 127 steps for 128
output IDs, excluding the first token. No KL or stock run was recorded.

| Input | Base PP | Base TG | MTP-3 PP | MTP-3 TG | Accepted | Matching IDs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 45.59 | 57.62 | 49.24 | 25.07 | 71/168 | 128/128 |
| 2048 | 227.67 | **64.60** | 218.09 | 53.70 | 69/174 | 128/128 |

MTP-3 decoded more slowly at both lengths in this single-card run.
Base is the default. The HTTP check below used automatic placement,
separate from the fixed-cache benchmark.

## Serving checks

| Engine | Image reader | Cached tokens on repeat | Prompt tokens |
| --- | --- | ---: | ---: |
| Qwen4 | GPU | 1131 | 1136 |
| Glimmer SM86 | GPU | 227 | 228 |
| Nano SM86 | Pixtral BF16, automatic CPU | 76 | 78 |

Each cold request reused zero tokens. All three servers identified two
different images, called the weather tool for Paris without forced
selection and returned separate reasoning and final content. Qwen4
also restored a saved slot after a different request. Its test config
explicitly requested GPU Vision and six prompt cache slots. Nano needed
only its model path and port. These are individual checks, not a matrix
of qualified hardware and model combinations.

## SpillGate and CUPTI

The trace covers **35,529 launches** in an earlier SM86 build. We matched
the trace to the original binaries and their compiler records. **353/353 active project kernels** had zero spill stores and loads
over **35,207 launches**. The remaining 322 launches came from an external library.

| Original trace program | Project kernels | Project launches | External kernels | External launches |
| --- | ---: | ---: | ---: | ---: |
| strata | 220 | 18,195 | 0 | 0 |
| strata-glimmer-sm86 | 76 | 11,009 | 0 | 0 |
| strata-nemochonk-sm86 | 57 | 6,003 | 12 | 322 |
| Total | 353 | 35,207 | 12 | 322 |

CUPTI module-load records identified **12/12 external kernels** in
`libcublasLt.so.12.8.4.1`. The gate checks the SONAME, SHA-256 and
exact names at the recorded ELF offsets. The library SHA-256 is
`10b5e6631cf8115c661eb895ed1533826308b58f7956466f53d236a40c9b622c`.
These entries are `external_vendor`. Their spills are unknown. Unmatched
names fail the check. No prefix wildcard is accepted.

The trace does not cover Inkling or every compiled kernel. In a separate
compiler check, all 633 entries in `ink_cuda_backend.cu` had zero spills.
Some inactive upstream kernels still spill. [Building](BUILDING.md)
explains the difference between the default check and the strict target.

## Repeating a comparison

Record the GPU topology, power limit, model and binary hashes, CUDA
libraries, draft, cache, context, batch and exact command. Alternate
build order where possible. Compare the same prompt IDs, output limits
and cache state. Separate load time, first token, cold and warm prefill,
decode, draft acceptance and peak memory. Compare generated IDs before
claiming a speedup. For numerical tests state the reference, precision,
positions, mean KL and tails. Check tools, reasoning, image changes and
cache invalidation through the actual server.

The source checkout includes `tools/ampere-gate release.json --output results.json`.
See `tools/ampere_gate/README.md` for the input format. No matched
comparison against [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere)
was performed.
