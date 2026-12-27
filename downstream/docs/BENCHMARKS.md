# Tundra Benchmarks

Measured prompt and generation speeds on one to four RTX 3090s, in tokens per second.
The tables separate Tundra builds from earlier engines that ran the same model families.

[Qwen4](#qwen4-35b-a3b) · [Qwen3.8](#qwen38-flash-next) · [Hy4.1](#hy41-flash) · [Glimmer](#muse-glimmer-15-30b) · [Inkling](#inkling-2-mini) · [Nano](#mistral-5-nano) · [DeepSeek](#deepseek-v41-flash) · [Engine subsystems](#engine-subsystem-microbenchmarks) · [Methodology](#testbed-and-methodology)

## Testbed and methodology

| Item | Conditions |
| --- | --- |
| GPUs | 1–4 × NVIDIA GeForce RTX 3090, 24 GB each, Ampere `sm_86`. PCIe 3.0 x16, peer access, no NVLink. |
| Host | AMD EPYC 7642, 48 cores, AVX2. The release host had 512 GB of eight-channel DDR4-2133 (about 503 GiB usable). Some earlier tests used fewer channels or less RAM. |
| Release checks | Ubuntu 22.04 x86_64, CUDA 12.8.93, NVIDIA driver 610.43.02. Earlier builds varied. The usual 300 W per card was a limit, not a power measurement. |
| Rates | PP = prompt tokens processed per second. TG = tokens generated per second, generally after the first token. Engine times exclude model load and HTTP. Batch rows sum all requests. |
| Context | Input length unless marked as a window. K follows each source’s rounding. A slash separates results in the stated order. PP and TG can use different prompts. A dash means no verified value. |
| Cache | Cold prompts reuse no prefix. Warm runs keep the engine loaded and may reuse allocations. A cache hit is reported separately from fresh PP. |
| Quality | ID parity checks the generated sequence against a named reference. KL = 0 applies only to the compared distributions. A matching greedy sequence alone cannot establish it. |
| Builds | Tundra includes pre-release builds. Audit rows compare development binaries. Card rows come from the linked model cards. Fork means the earlier Strata fork. Maya and kernel rows are historical references. TP splits tensors. EP splits experts. |

## At a glance

| Model | Params | Quant | GPUs / Mode | Speculation | Prefill (PP) | Decode (TG) | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | 35B | IQ3_XXS | 1× | DFlash-2 | 3098.40 | 239.67 / 358.82 | Tundra, PP 2K, prose / code |
| [Qwen3.8-Flash-Next](#qwen38-flash-next) | 180B | IQ2_XS | 1× + RAM | MTP | 2014 | 87.1 | Strata baseline, 32K, vector on |
| [Hy4.1-Flash](#hy41-flash) | 220B | Maya-S | 4× TP | DFly2.1 | 2151.12 | 188.43 | Native TP build, PP 32K, short code |
| [Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b) | 30B | IQ3_XXS | 1× | DFlash-2 | 1726.43 | 420.85 | Tundra, 300 W code median |
| [Inkling-2-Mini](#inkling-2-mini) | 26.4B | IQ3_XXS | 1× | DSpark | - | 151.41 | Tundra, short prose |
| [Mistral-5-Nano](#mistral-5-nano) | 95B | MXFP4 | 1× + RAM | Off | 227.67 | 64.60 | Tundra, 2K, frozen cache |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash) | 763.2B (1214) | IQ2_XXS | NVMe profile | - | - | - | No full Tundra run. Older Maya results below. |

The **quick commands** use the Linux v0.1.0 archives. Follow the [model setup](../../README.md#models) first to download weights and generate the JSON files. Run one command at a time. Each starts a server with the selected profile. Historical timings require the original builds, prompts and settings.

## Qwen4-35B-A3B

[GSQ-RCO pack](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) · 35B MoE, 3B active, 40 layers with recurrent and sparse attention. All experts fit on one card.

The fork used INT8 tensor cores for fused prefill on 39 of 40 layers. Its batch tests generated 256 tokens per request. The [Maya comparison](https://github.com/mw00/project-maya/pull/1579) used Q8 KV and 200 greedy output tokens for decode. Its baseline (`2d09df1a`) diverged from plain decoding with speculation enabled.

| Configuration | Quant | GPUs / Topology | Speculation | Context | Prefill (PP) | Decode (TG) | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Strata 5a390ff9c | IQ3_XXS | 1× | Off | 2048 / 36 | 3589.94 | 181.05 / 189.55 | Prose / code |
| Tundra | IQ3_XXS | 1× | Off | 2048 / 36 | 3713.17 | 187.54 / 189.04 | Prose / code |
| Strata 5a390ff9c | IQ3_XXS | 1× | DFlash-2 | 2048 / 36 | 3369.67 | 234.60 / 345.60 | Prose / code |
| Tundra | IQ3_XXS | 1× | DFlash-2 | 2048 / 36 | 3098.40 | 239.67 / 358.82 | Prose / code |
| Audit, initial | IQ3_XXS | 1× | DFlash-2 | Mixed | 3137.39 / 3137.54 | 352.40 / 352.32 | Reference / candidate means |
| Audit, first | IQ3_XXS | 1× | DFlash-2 | Mixed | 1835.85 / 2390.32 / 2909.12 / 2901.68 | 339.67 / 351.23 / 357.59 / 357.84 | ABBA, slow first PP |
| Audit, warm | IQ3_XXS | 1× | DFlash-2 | Mixed | 2926.94 / 2590.49 / 3091.54 / 3054.47 | 358.07 / 353.19 / 358.19 / 358.29 | ABBA |
| Audit, repeatable | IQ3_XXS | 1× | DFlash-2 | Mixed | 3123.33 / 3118.16 / 3131.54 / 3093.97 | 358.10 / 356.27 / 356.47 / 357.29 | ABBA |
| Audit, packaged | IQ3_XXS | 1× | DFlash-2 | Mixed | 3175.94 / 3169.12 | 359.63 / 357.83 | Reference / candidate means |
| Fork, single stream | IQ3_XXS | 1× | DFlash-2 | 16K window | - | 265.2 / 298.1 / 409.2 | Prose / code / JSON |
| Fork, single stream | IQ3_XXS | 1× | DFlash-2 | 256K window | - | 264.1 / 294.5 / 406.7 | INT8 KV, same order |
| Fork, single stream | IQ3_S | 1× | DFlash-2 | 256K window | - | 260.5 / 277.6 / 399.0 | INT8 KV, same order |
| Fork, single stream | UD-IQ4_XS | 1× | DFlash-2 | 16K window | - | 284.9 / 317.1 / 393.4 | Same order |
| Fork, editing | IQ3_XXS | 1× | DFlash-2 | 16K window | - | 1003.7 / 981.2 | Code edit / JSON file write |
| Fork, editing | IQ3_XXS / IQ3_S | 1× | DFlash-2 | 256K window | - | 951.8 / 936.5 | Code edit by quant |
| Fork, editing | UD-IQ4_XS | 1× | DFlash-2 | 16K window | - | 1039.2 / 319.5 | Code edit / JSON file write |
| Fork, batch | IQ3_XXS | 1× | - | 8 / 16 / 24 slots | - | 397.4 / 506.4 / 550.2 | INT8 / INT8 / Q4_0 KV |
| Fork, batch | UD-IQ4_XS | 1× | - | 8 / 16 / 24 slots | - | 394.6 / 518.0 / 581.2 | Q4_0 KV |
| Fork, batch | IQ3_XXS | 2× replicas | - | 16 / 32 / 48 slots | - | 794.4 / 967.2 / 1026.3 | INT8 / INT8 / Q4_0 KV |
| Fork, batch | UD-IQ4_XS | 2× replicas | - | 16 / 32 / 48 slots | - | 785.1 / 970.4 / 1071.7 | Q4_0 KV |
| Fork, vector on | UD-IQ4_XS | 1× | Off | 16K window | - | 176 | Thinking off |
| Fork, vector off | UD-IQ4_XS | 1× | MTP | 256K window | 2496.9 / 3006.4 | 288.8 / 319.6 | 2K / 8K PP, prose / code, Vision |
| Fork, vector off | UD-IQ4_XS | 1× | Off | 256K window | - | 181.4 | Single step |
| Fork, fused down | IQ3_XXS | 1× | - | 2K / 8K / 16K | 2992 / 4594 / 4815 | - | Before fusion 1497 / 1857 / 1923 |
| Fork, fused down | IQ3_XXS | 1× | - | 261632 | 3447 | - | 4786 MiB free |
| Fork, service | IQ3_XXS | 1× | DFlash-2 | 2K / 8K | 4069 / 5021 | 698 | Before 1630 / 2248 PP, 729 edit TG |
| Maya, cold | UD-IQ4_XS | 1× | Off | 2K / 8K | 3472 / 3294 | - | Before 1705 / 1460 |
| Maya, cold | IQ3_XXS | 1× | Off | 2K / 8K | 3250 / 3121 | - | Before 1808 / 1531 |
| Maya, plain | UD-IQ4_XS | 1× | Off | 24 / 2048 | - | 112.8 / 108.0 | Before 70.1 / 68.6 |
| Maya, plain | IQ3_XXS | 1× | Off | 24 / 2048 | - | 119.8 / 114.9 | Before 92.5 / 89.8 |
| Maya, draft | UD-IQ4_XS | 1× | MTP / MTP + lookup | 2048 | - | 154.3 / 176.0 | Before 70.1 / 63.7 |
| Maya, draft | IQ3_XXS | 1× | MTP / MTP + lookup | 2048 | - | 175.0 / 220.1 | Before 92.1 / 96.5 |

**Verified highlights**

- The first four rows are medians of four runs at 300 W. PP generated two tokens. Each TG test generated 256. Base ran in separate sessions. The Q4_0 draft pair ran stock first. Drafted PP fell 8.05% against stock. Base code TG also fell slightly.
- Each mode matched stock on 2056/2056 IDs. Switching modes matched only 54/256 prose and 84/256 code IDs. Drafted first-token KL against stock averaged 0.00001292 over three prompts (max 0.00003875). Base KL was unmeasured.
- The packaged audit matched 2056/2056 IDs, 32/32 steered IDs and 10/10 logit rows byte for byte (KL = 0). In ABBA order, A is build `3a0fa1488`, B the candidate in each audit. Each arm processed 18829 prompt tokens and 2048 decode steps.
- Vision KL was 0.45094 across CUDA 11 and 12.8, then zero with both builds on 12.8 (nine identical arrays). Both builds still failed 133 IQ4_XS kernel checks. The [UD pack](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF) timings use other builds.

**Quick command**

```sh
bin/tundra serve --config qwen4.json
```

## Qwen3.8-Flash-Next

[GSQ-RCO pack](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF) · 180B MoE (179.99B total, about 6B active), 48 layers plus an n-gram table. One card uses CPU experts. More cards can split layers.

| Configuration | Quant | GPUs / Topology | Speculation | Context | Prefill (PP) | Decode (TG) | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Tundra smoke test | UD-IQ4_XS | 1× NVMe | DFlash-2 | 3 | - | - | 16 outputs, 79.2 ms PP, 1424.2 ms TG |
| Strata, vector on | IQ3_S | 1× RAM | MTP | 4K / 32K | 890 / 1840 | 58.1 / 59.0 | First token 4.6 / 17.9 s |
| Strata, vector on | IQ3_S | 1× RAM | MTP | 131072 / 261120 | 1768 / 1546 | 46.6 / 39.5 | First token 74.2 / 169.1 s |
| Strata, vector on | IQ2_XS | 1× RAM | MTP | 4K / 32K | 1164 / 2014 | 84.2 / 87.1 | First token 3.6 / 16.3 s |
| Strata, vector on | IQ2_XS | 1× RAM | MTP | 131072 / 261120 | 2001 / 1669 | 79.6 / 47.3 | First token 65.6 / 156.6 s |
| Coder, vector on | IQ1_M | 1× RAM | MTP | 4K / 32K | 1228 / 2162 | 79.9 / 81.3 | 23.3 GB VRAM, 29 GB RAM |
| Coder, vector on | IQ1_M | 1× RAM | MTP | 131072 / 261120 | 2294 / 2029 | 78.0 / 64.3 | TG at 261120 ranged from 56.8 to 71.7 |
| Coder, vector off | IQ1_M | 1× RAM | MTP | 4K / 32K | - | 80.2 / 83.6 | Same setup |
| Coder, resident | IQ1_M | 1× RAM | MTP | 4K / 32K | 1252 / 2163 | 75 / 75 | RAM limited to 28 GB |
| Coder, resident | IQ1_M | 1× RAM | MTP | 4K / 32K | 106 / 244 | 55 / 60 | RAM limited to 16 GB |
| Coder, mapped | IQ1_M | 1× mmap | MTP | 4K / 32K | 63 / 146 | 8 / 10 | RAM limited to 10 GB |
| Coder, resident | IQ1_M | 1× RAM | MTP | 4K / 32K | 1100 / 2012 | 31 / 31 | 12.6 GB VRAM, about 29 GB RAM |
| Strata 0.2.0 beta | IQ3_S | 1× | - | 32K / 130K | 1932 / 2005 | 88.3 / 88.4 | Peak 23813 MiB |
| Strata 0.2.0 beta | IQ3_S | 2× | - | 32K / 130K | 2802 / 3953 | 122.6 / 121.2 | Peak 23771 / 23905 MiB |
| Strata 0.2.0 beta | IQ3_S | 3× | - | 32K / 130K | 2807 / 4461 | 115.5 / 126.9 | 130K TG ranged from 68.8 to 128.7 |
| Strata 0.2.0 beta | IQ3_S | 4× | - | 32K / 130K | 3225 / 4399 | 126.4 / 118.2 | Four-run medians |
| Strata 0.2.0 beta, warm | IQ3_S | 1× / 2× | - | 32K | 1937 / 2844 | 89.8 / 124.4 | Last three repeats |
| Strata 0.2.0 beta, warm | IQ3_S | 3× / 4× | - | 32K | 2866 / 3345 | 114.3 / 127.3 | Last three repeats |
| Strata 0.2.10 | UD-IQ4_XS | 1× | DFlash-2 | 16K | 1828 / 1791 / 1832 | 110.3 / 91.3 / 87.1 | Code / English / Russian |
| Strata 0.2.10 | UD-IQ4_XS | 1× | DFlash-2 | 64K | - | 106.4 | Code |
| Strata 0.2.10 | UD-IQ4_XS | 2× | DFlash-2 | 16K | 2550 | 151.4 / 126.2 / 114.6 | Mean PP, code / English / Russian TG |
| Strata 0.2.10 | UD-IQ4_XS | 2× | DFlash-2 | 16K | - | 144 / 126 / 118 | Separate run, same order |
| Strata 0.2.10 | UD-IQ4_XS | 2× | DFlash-2 | 2K / 128K | - / 3500 | 151–152 / 146–147 | Code, rounded 128K PP |
| Strata 0.2.10 | UD-IQ4_XS | 2× | DFlash-2 | 2K–128K | - | 146–153 / 149–168 | Code / file edits |
| Strata 0.2.10 | UD-IQ4_XS | 2× | DFlash-2 | 2K–128K | - | 121–132 / 111–119 | English / Russian |
| Strata, essay | UD-IQ4_XS | 1× | DFlash-2 | 64K PP / 16K TG | 1930 | 90–93 | Four RAM channels |
| Strata, essay | UD-IQ4_XS | 2× split | DFlash-2 | 64K PP / 16K TG | 3390 | 121–130 | Four RAM channels |
| Strata, essay | UD-IQ4_XS | 3× split | DFlash-2 | 64K PP / 16K TG | 3850 | 127–129 | Four RAM channels |
| Strata, essay | UD-IQ4_XS | 4× split | DFlash-2 | 64K PP / 16K TG | 4080 | 118–129 | Four RAM channels |
| Strata, draft test | UD-IQ4_XS | 1× / 2× | Off | - | - | 70 / 78 | Separate prompts from essay series |
| Strata, draft test | UD-IQ4_XS | 1× / 2× | DFlash-2 | - | - | 102–103 / 112 | Same card order |
| Strata, prose | IQ3_S / UD-IQ4_XS / UD-Q4_K_XL | 2× split | DFlash-2 | - | - | 138–147 / 126–130 / 102–110 | By quant |
| Card, T=1 | UD-IQ4_XS | 1× | DFlash-2 | 4.4K | 1743 | 132.6 | 48 visits |
| Card, T=2 | UD-IQ4_XS | 1× | DFlash-2 | 4.4K | 1205 | 90.5–92.1 | 64 visits |
| Card, T=1 | UD-IQ4_XS | 2× auto | DFlash-2 | 17.3K | 3390–3508 | 171.5–193.4 | Split at 24 |
| Card, T=2 | UD-IQ4_XS | 2× cyclic | DFlash-2 | 17.3K | 2128–2149 | 98–100 | Auto split at 25 |
| Card, T=2 | UD-IQ4_XS | 2× cyclic | DFlash-2 | 17.3K | 2077–2149 | 98–101 | Balanced 32 / 32 visits |

**Verified highlights**

- The Tundra check timed a tiny request. A separate DFlash-2 check matched 8/8 IDs. The longer [scaling runs](https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090) used earlier builds.
- The GSQ-RCO curves average two cold documents per depth, 512 greedy tokens each, vector on layers 1–47. Strata 0.1.38 used 125 GB RAM. Peak VRAM reached 23.8 GB. The [Coder pack](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Coder-Strata-GGUF) removes half the experts.
- The [IQ3_S scaling test](https://x.com/superalesha/status/2116590021922918745) used a vector at 1.0 and four repeats per point, with zero prefix reuse across 32 requests. Warm medians exclude the first request after loading. The 0.2.10 series used the UD pack and a vector.
- The [Looped tests](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) used eight RAM channels and INT8 KV. T=2 repeats layers. The one- and two-card prompts differ.

**Quick command**

```sh
bin/tundra serve --config flash.json
```

## Hy4.1-Flash

[Maya-S and other packs](https://huggingface.co/alesha-pro/Hy4.1-Flash-Uncensored) · [Tencent](https://huggingface.co/tencent/Hy4.1-Flash) counts 220B including Engram, 12B active. The pack is labeled 224B. Use one card with offload or two or four cards in parallel.

In the **matrix** rows, PP runs in order from 8K to 32K to 256K. TG uses short code then 256K. Chat rows give PP and TG for short code, extended code and Russian prose in that order. XS means Maya-XS-8GB. S means Maya-S (IQ2_S).

| Configuration | Quant | GPUs / Topology | Speculation | Context | Prefill (PP) | Decode (TG) | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Native | XS | 1× offload | DFly2.1 | Matrix | 804.79 / 1184.93 / 1088.85 | 27.17 / 37.09 | NVMe Engram |
| Native | XS | 2× TP | DFly2.1 | Matrix | 905.79 / 1035.09 / 859.72 | 132.59 / 120.05 | NVMe Engram |
| Native | XS | 4× TP | DFly2.1 | Matrix | 1379.47 / 2153.42 / - | 153.46 / - | NVMe Engram |
| Native | S | 1× offload | DFly2.1 | Matrix | 734.52 / 1169.76 / 1077.36 | 29.13 / 26.46 | NVMe Engram |
| Native | S | 2× TP | DFly2.1 | Matrix | 904.64 / 1052.02 / 958.19 | 91.20 / 49.50 | NVMe Engram |
| Native | S | 4× TP | DFly2.1 | Matrix | 1367.36 / 2151.12 / 1784.73 | 188.43 / 146.95 | NVMe Engram |
| Native | AngelSlim Q3_K | 1× offload | DFly2.1 | Matrix | 617.56 / 1066.91 / 991.40 | 20.83 / 29.22 | NVMe Engram |
| Native | AngelSlim Q3_K | 2× TP | DFly2.1 | Matrix | 794.65 / 913.29 / 841.10 | 37.61 / 38.83 | NVMe Engram |
| Native | AngelSlim Q3_K | 4× TP | DFly2.1 | Matrix | 1347.50 / 2096.39 / 1744.22 | 124.95 / 172.54 | NVMe Engram |
| Earlier | XS | 1× offload | DFly2.1 | Matrix | 1099.05 / 1209.29 / 875.95 | 28.72 / 34.76 | RAM Engram |
| Earlier | XS | 2× EP | DFly2.1 | Matrix | 1204.56 / 1182.08 / 1071.77 | 128.81 / 138.81 | RAM Engram |
| Earlier | XS | 4× EP | DFly2.1 | Matrix | 1992.22 / 1970.79 / 1860.02 | 115.01 / 159.99 | RAM Engram |
| Earlier | S | 1× offload | DFly2.1 | Matrix | 1023.49 / 1137.17 / 1126.24 | 27.03 / 22.92 | RAM Engram |
| Earlier | S | 2× EP | DFly2.1 | Matrix | 1123.35 / 1104.69 / 1003.14 | 94.94 / 53.91 | RAM Engram |
| Earlier | S | 4× EP | DFly2.1 | Matrix | 1946.58 / 1928.12 / 1818.53 | 147.21 / 124.60 | RAM Engram |
| Earlier | AngelSlim Q3_K | 1× offload | DFly2.1 | Matrix | 749.35 / 369.82 / 847.85 | 18.67 / 25.26 | Direct I/O |
| Earlier | AngelSlim Q3_K | 2× EP | DFly2.1 | Matrix | 931.97 / 905.61 / 816.67 | 34.22 / 32.79 | Direct I/O |
| Earlier | AngelSlim Q3_K | 4× EP | DFly2.1 | Matrix | 1030.18 / 1069.65 / 951.77 | 85.70 / 117.15 | Direct I/O |
| Chat | XS | 1× offload | DFly2.1 | 129 / 83 / 74 | 25.83 / 34.66 / 35.90 | 27.17 / 48.15 / 31.68 | 16K window |
| Chat | XS | 2× TP | DFly2.1 | 129 / 83 / 74 | 166.93 / 247.91 / 247.33 | 132.59 / 98.92 / 47.44 | 16K window |
| Chat | XS | 4× TP | DFly2.1 | 129 / 83 / 74 | 59.66 / 558.55 / 549.78 | 153.46 / 149.23 / 62.49 | 16K window |
| Chat | S | 1× offload | DFly2.1 | 129 / 83 / 74 | 21.76 / 28.21 / 30.09 | 29.13 / 37.83 / 26.23 | 16K window |
| Chat | S | 2× TP | DFly2.1 | 129 / 83 / 74 | 89.93 / 104.44 / 94.42 | 91.20 / 66.52 / 37.18 | 16K window |
| Chat | S | 4× TP | DFly2.1 | 129 / 83 / 74 | 58.14 / 537.22 / 533.14 | 188.43 / 134.37 / 63.21 | 16K window |
| Chat | AngelSlim Q3_K | 1× offload | DFly2.1 | 129 / 83 / 74 | 15.36 / 17.35 / 17.73 | 20.83 / 35.38 / 24.53 | 16K window |
| Chat | AngelSlim Q3_K | 2× TP | DFly2.1 | 129 / 83 / 74 | 55.57 / 64.83 / 58.24 | 37.61 / 46.38 / 27.85 | 16K window |
| Chat | AngelSlim Q3_K | 4× TP | DFly2.1 | 129 / 83 / 74 | 52.10 / 361.81 / 365.25 | 124.95 / 149.77 / 62.34 | 16K window |
| Card, vector off | - | 4× | DFly2.1 | Short / 256K | - | 145.6 / 124.6 | Separate steering test |
| Card, vector on | - | 4× | DFly2.1 | Short / 256K | - | 152.1 / 130.9 | Pack unspecified in speed table |
| Tundra, vector on | S | 4× TP | Off / DFly2.1 | 3 | - | - | 16 outputs, 4731.6 / 2026.2 ms TG |
| Tundra, vector on | S | 4× TP | Off / DFly2.1 | 7 | - | - | 16 outputs, 4727.6 / 1037.2 ms TG |
| Audit, vector on | S | 2× EP | DFly2.1 | 129 | - | - | 64 outputs, 3229.1 ms PP, 880.5 ms TG |
| Audit, vector on | S | 4× TP | DFly2.1 | 129 | - | - | 64 outputs, 3915.9 ms PP, 3016.1 ms TG |

**Verified highlights**

- Native build `e0a4b2e64` and earlier build `760b98a60` used the same input IDs and output lengths at 300 W per card. Engram placement changed too. The four-card native XS run lacks a qualified 256K measurement. These rows do not establish a speedup over the previous Hy4 generation.
- Each chat series started a fresh server and reused no prefix. The 83-token code and 74-token Russian prompts generated 600 and 400 tokens. On four cards, S fell from 188.43 on short code to 63.21 on Russian prose.
- With the rank-three vector, both TP4 and EP2 matched their own plain reference on 64/64 IDs. They accepted 54/62 and 52/53 proposals respectively. After a graph fix, both short-prompt retests matched 16/16 IDs. Their 4096-token window disabled the sliding cache ring and slowed decode.

**Quick command**

```sh
python configs/launch.py 4 --weights models/hy41 --print-config > hy41.json
bin/tundra serve --config hy41.json --tp 4
```

## Muse-Glimmer-1.5-30B

[GGUF and packed INT4](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) · [29.6B including Vision](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), a dense model with 39 sliding and 13 global attention layers. One card handles long context. The Linux kernel tests also cover two and four cards.

The **short code test** uses 2183 uncached tokens and stops at 128 outputs. The sustained suite runs to EOS on code (383 tokens), arithmetic (362) and retrieval (9216). Triples follow that order.

| Configuration | Quant | GPUs / Topology | Speculation | Context | Prefill (PP) | Decode (TG) | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Tundra, 300 W | IQ3_XXS | 1× | Off | 2183 | 1761.62 | 61.75 | Median, draft loaded |
| Tundra, 300 W | IQ3_XXS | 1× | DFlash-2 | 2183 | 1726.43 | 420.85 | Median, Q4_K draft |
| Earlier build, 350 W | IQ3_XXS | 1× | Off | 2183 | 1894.55 / 1864.23 | 63.14 / 62.99 | First / second |
| Earlier build, 350 W | IQ3_XXS | 1× | DFlash-2 | 2183 | 1844.72 / 1838.13 | 450.08 / 455.11 | First / second |
| Audit, 300 W | IQ3_XXS | 1× | Off | 2183 | 1830.99–1848.95 / 1829.52–1839.59 | 63.121 / 63.091 | Reference / candidate, PP ranges and TG means |
| Audit, 300 W | IQ3_XXS | 1× | DFlash-2 | 2183 | 1794.94–1814.84 / 1796.74–1801.29 | 442.177 / 440.939 | Reference / candidate, PP ranges and TG means |
| Audit, adapter | IQ3_XXS | 1× | Off / DFlash-2 | 2183 | 1778.10 / 1777.56 | 62.915 / 447.154 | 128/128 IDs |
| Audit, packaged | IQ3_XXS | 1× | DFlash-2 | 2183 | - | 443.716 / 441.944 | Vector off / on |
| Audit, adapter | IQ3_XXS | 1× | DFlash-2 | 2183 | 1707.5 | 445.164 | Vector on |
| Kernel, long | IQ3_XXS | 1× | Off | 256K window | 1474 | 54.9 | Q4 KV, 11760 MiB peak |
| Kernel, long | IQ2_XS | 1× | Off | 256K window | 1419 | 59.4 | INT8 KV, 10564 MiB peak |
| Kernel, long | IQ2_XS | 1× | DFlash-2 | 128K window | 1603 | 206.7 | Q4 KV, 11676 MiB peak |
| Kernel, long | IQ3_XXS | 1× | DFlash-2 | 256K window | 1509 | 210.9 | INT8 KV, 14102 MiB peak |
| Kernel, long | IQ3_S | 1× | DFlash-2 | 256K window | 1572 | 183.9 | INT8 KV, 14892 MiB peak |
| llama.cpp | IQ3_XXS | 1× | Off | - | - | 50.2 | Target only |
| Kernel, plain | IQ3_XXS | 1× / 2× / 4× | Off | - | - | 65.2 / 97.7 / 125.4 | Target only |
| Kernel, plain | IQ2_XS | 4× | Off | - | - | 132.1 | Target only |
| Kernel, burst | IQ3_XXS / IQ2_XS | 4× | DFlash-2 | - | - | 776.3 / 860.9 | 128 outputs only |
| llama.cpp | IQ3_XXS | 1× | DFlash-2 | Suite | 1373 | 114.0 / 148.9 / 140.9 | PP for retrieval only |
| Kernel, sustained | IQ3_XXS | 1× | DFlash-2 | Suite | 2067 | 272.5 / 324.3 / 305.3 | PP for retrieval only |
| Kernel, sustained | IQ2_XS | 1× | DFlash-2 | Suite | 1869 | 231.1 / 294.5 (cap) / 315.0 | PP for retrieval only |
| Kernel, sustained | IQ2_S | 1× | DFlash-2 | Suite | 1924 | 282.9 / 321.1 / 290.2 | PP for retrieval only |
| Kernel, sustained | IQ3_S | 1× | DFlash-2 | Suite | 2138 | 275.6 / 301.6 / 299.3 | PP for retrieval only |
| Kernel, sustained | IQ3_XXS | 2× | DFlash-2 | Suite | 2625 | 315.8 / 387.4 / 375.5 | PP for retrieval only |
| Kernel, sustained | IQ2_XS | 2× | DFlash-2 | Suite | 2463 | 310.4 / 400.9 / 378.6 | PP for retrieval only |
| Kernel, sustained | IQ3_XXS | 4× | DFlash-2 | Suite | 3135 | 467.9 / 441.8 / 470.0 | PP for retrieval only |
| llama.cpp | - | 1× | DFlash-2 | Suite | 848 / 1083 / 1324 | 156.05 / 221.05 / 178.72 | 15 draft tokens |
| muse-inference | Packed INT4 | 1× | DFlash-2 | Suite | 1303 / 1905 / 2236 | 151.19 / 205.67 / 184.73 | DF15 |
| Kernel | Packed INT4 | 1× | DFlash-2 | Suite | 1823 / 1657 / 1662 | 236.63 / 300.04 / 267.58 | A8 FP32 |
| Kernel | Packed INT4 | 2× | DFlash-2 | Suite | 1988 / 1874 / 2076 | 343.66 / 406.63 / 363.02 | mix BF16 |
| Kernel | Packed INT4 | 4× | DFlash-2 | Suite | 2381 / 2170 / 2751 | 393.23 / 541.30 / 486.41 | mix BF16 |
| Kernel, vector off | Packed INT4 | 1× | DFlash-2 | Suite | - | 249.94 / 317.49 / 284.00 | 24.69 / 24.97 / 26.09 ms/round |
| Kernel, vector on | Packed INT4 | 1× | DFlash-2 | Suite | - | 256.65 / 324.26 / 285.86 | 24.99 / 25.27 / 26.45 ms/round |
| Kernel, vector off | Packed INT4 | 2× | DFlash-2 | Suite | - | 362.91 / 428.15 / 381.48 | 18.20 / 18.66 / 19.39 ms/round |
| Kernel, vector on | Packed INT4 | 2× | DFlash-2 | Suite | - | 352.95 / 407.74 / 390.00 | 18.62 / 18.97 / 19.68 ms/round |

**Verified highlights**

- At 300 W, a16 with an FP32 link took 12 draft rounds versus 127 serial steps. Serial / graph / graph / serial PP was 1774.54 / 1732.10 / 1720.75 / 1748.69. TG was 61.8918 / 420.102 / 421.594 / 61.6066. All 128 IDs matched. The median ratio was 6.8× at 300 W and 7.2× at 350 W on this predictable prompt.
- Against an independent reference using the same quantized weights, the last 1800 positions after a 383-token prefix gave mean KL 0.005524, p95 0.0208021, max 1.2938233 and 1775/1800 matching top choices. Only the mean cleared 0.01.
- Both steered paths matched the steered reference on 128/128 IDs. They first differed from plain output at token 109. Packed INT4 steering added 1.2–1.3% per round on one card and 1.5–2.4% on two.
- Long-context peaks cover the runner process only. The pack reports 260656 input tokens and 6/6 facts, but also labels one row 128K. That row retains the listed window without a full-length retrieval claim.

**Quick command**

```sh
bin/tundra serve --config glimmer.json
```

## Inkling-2-Mini

[GSQ-RCO pack](https://huggingface.co/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF) · [26.4B looped MoE](https://huggingface.co/thinkingmachines/Inkling-2-Mini), 3.4B active and 5.4B effective across 48 layer visits. One card holds the experts.

| Configuration | Quant | GPUs / Topology | Speculation | Context | Prefill (PP) | Decode (TG) | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Tundra, plain | IQ3_XXS | 1× | Off | 2K / 8K PP | 2716.54 / 2633.41 | 130.83 / 130.69 | Prose / code, 160 outputs |
| Tundra, drafted | IQ3_XXS | 1× | DSpark Q8_0 | 51 / 49 | - | 151.41 / 155.59 | Prose / code, 160 outputs |
| Tundra, plain | IQ2_S | 1× | Off | 2K / 8K PP | 2728.85 / 2645.31 | 134.88 / 134.79 | Prose / code, 160 outputs |
| Tundra, drafted | IQ2_S | 1× | DSpark Q8_0 | 51 / 49 | - | 157.89 / 165.23 | Prose / code, 160 outputs |
| Audit, vector on | IQ3_XXS | 1× | Off / DSpark | 51 | - | 119.5 / 170.5 | 64 outputs, 40/62 accepted |
| Audit, warm reference | IQ3_XXS | 1× | Off | 2K / 8K PP | 2679.83 / 2580.74 | 131.31 / 130.37 | Prose / code |
| Audit, warm candidate | IQ3_XXS | 1× | Off | 2K / 8K PP | 2747.17 / 2631.26 | 132.35 / 132.06 | Prose / code |
| Audit, warm reference | IQ3_XXS | 1× | DSpark | 2K / 8K PP | 2728.85 / 2611.83 | 134.75 / 152.89 | Prose / code |
| Audit, warm candidate | IQ3_XXS | 1× | DSpark | 2K / 8K PP | 2705.97 / 2626.91 | 137.18 / 150.48 | Prose / code |
| Audit, cold synthetic | IQ3_XXS | 1× | Off | 2048 | 2440.00 / 2382.95 | 112.50 / 112.80 | Reference / candidate, 244 outputs |
| Audit, cold synthetic | IQ3_XXS | 1× | DSpark | 2048 | 2054.35 / 2220.30 | 273.00 / 291.05 | Reference / candidate, 244 outputs |
| Adapter, q4_lite | IQ3_XXS | 1× | Off | 51 / 49 | - | 132.36 / 128.23 | Prose / code |
| Adapter, q4_lite | IQ3_XXS | 1× | DSpark | 51 / 49 | - | 133.78 / 144.29 | Prose / code |
| Adapter, flash_next | IQ3_XXS | 1× | DSpark | 51 / 49 | - | 134.93 / 144.55 | Prose / code |
| Maya 1.1.84 | IQ3_S | 1× | Off / DSpark | 2K / 8K PP | 2511 / 2556 | 125.4 / 183.8 | Vector on 124.9 / 190.3 TG |
| Maya 1.1.84 | IQ3_XXS | 1× | Off / DSpark | 2K / 8K PP | 2515 / 2561 | 126.5 / 198.6 | FP8 KV |
| Maya 1.1.84 | Q2_K_XL | 1× | Off / DSpark | 2K / 8K PP | 2519 / 2566 | 128.6 / 208.6 | FP8 KV |
| Maya 1.1.84 | IQ2_S | 1× | Off / DSpark | 2K / 8K PP | 2528 / 2572 | 131.2 / 231.3 | FP8 KV |
| Maya, two integer limbs | UD-Q4_K_XL | 1× | Off | 47 | - | 120.29 | Mean KL 0.00003746 at fixed FP16 KV |
| Maya, lookup kernel | UD-Q4_K_XL | 1× | Off | Short | - | 112.62–112.83 / 116.33–116.60 | Before / after, Python |
| Maya, resident | UD-Q4_K_XL | 1× | Off | Short | - | 112 | llama.cpp baseline 57 |
| Maya, attention | UD-Q4_K_XL | 1× | Off | 65K | - | 77 / 84 | FP16 / FP8 KV, previously 63 / 53 |
| Maya, NVFP4 | UD-Q4_K_XL | 1× | Off | - | - | 121.2 / 127.2 | Before / after two FP16 limbs |
| Maya, resident | UD-Q4_K_XL | 1× | Off | 47 | - | 128.7 | FP8 KV, 344K window |
| Maya, resident | UD-Q4_K_XL | 1× | Off | 4K / 64K | 2742 / 2361 | 124.2 / 105.6 | FP8 KV |
| Maya, resident | UD-Q4_K_XL | 1× | Off | 128K / 340K | 2079 / 1473 | 90.6 / 62.3 | FP8 KV |
| Maya, lookup | UD-Q4_K_XL | 1× | Copy | - | - | 488.9 / 113.4 / 113.6 | Python edit / fresh prose / fresh code |
| Maya, synthetic KV | UD-Q4_K_XL | 1× + host | - | 1048064 | - | 10.55 / 18.13 | GPU staging / selected layers on 24 CPU threads |

**Verified highlights**

- The first four rows used a warm engine and 159 timed steps after the first token. Drafted prose took 1.0501 and 1.0070 seconds respectively.
- The warm audit used FP8 KV and a 131072-token window. Adapter replay matched 244/244 prose and 964/964 code IDs. The separate 244-token speculative check found zero logit hash differences.
- With a vector scaled to 0.5 on layers 6–17, plain and DSpark matched 64/64 IDs. Steering changed 59/64 IDs relative to the unsteered run.
- The cold synthetic test varied widely. DSpark candidate TG ranged from 270.0 to 312.1. The [Maya results](https://github.com/alesha-pro/maya-inkling-mini) use a separate engine.

**Quick command**

```sh
bin/tundra serve --config inkling.json
```

## Mistral-5-Nano

[NemoChonk Nano pack](https://huggingface.co/alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata) · 95B MoE, 7B active. The MXFP4 runner splits experts between GPU and RAM on one or two cards. Three cards held the entire model.

| Configuration | Quant | GPUs / Topology | Speculation | Context | Prefill (PP) | Decode (TG) | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Tundra, 196 slots | MXFP4 | 1× RAM | Off | 24 / 2048 | 45.59 / 227.67 | 57.62 / 64.60 | 128 outputs |
| Tundra, 196 slots | MXFP4 | 1× RAM | MTP-3 | 24 / 2048 | 49.24 / 218.09 | 25.07 / 53.70 | 71/168 and 69/174 accepted |
| Audit, 203 slots | MXFP4 | 1× RAM | Off | 24 | 61.35 / 56.69 | 65.75 / 63.42 | Reference / candidate means |
| Audit, 203 slots | MXFP4 | 1× RAM | MTP-3 | 24 | 56.11 / 61.51 | 51.35 / 52.91 | Reference / candidate means |
| Audit, packaged | MXFP4 | 1× RAM | Auto (off) | 24 | 79.74 | 96.02 | 203 slots, 400 outputs |
| Audit, packaged | MXFP4 | 1× RAM | MTP | 24 | 77.58 | 103.65 | 250/447 accepted |
| Audit, adapter | MXFP4 | 1× RAM | Off / MTP | 24 | 77.374 / 146.535 | 96.2448 / 103.411 | 400/400 IDs in each mode |
| Kernel, CUDA 12.6 | MXFP4 | 1× RAM | Off / MTP | 2048 | 356 | 80.8 / 99.5 | Best warm MTP 103.7–108.5 |
| Kernel, CUDA 12.6 | MXFP4 | 2× RAM | Off / MTP | 2048 | 1969 | 109.7 / 157.4 | Best MTP 173.5–182.2 |
| Kernel, CUDA 12.6 | MXFP4 | 3× resident | Off / MTP | 2048 | 4196 | 129.0 / 177.8 | Best MTP 187.6, PP 5980 at 8K |
| Kernel, CUDA 12.6 | MXFP4 | 4× TP | Off / MTP | 2048 | 5462 | 214.5 / 299.9 | Best MTP 346.3 |
| Earlier kernel | MXFP4 | 4× layer split | Off / MTP-3 | 512 | - | 67.32 / 96.60 | Historical baseline |
| Kernel 6f2cbef | MXFP4 | 4× TP | Off / MTP-3 | 512 | - | 228.90 / 345.05 | Single sequence |
| Earlier kernel | MXFP4 | 4× layer split | Off PP / MTP-3 TG | 2048 | 800.73 | 79.61 | Historical baseline |
| Kernel 6f2cbef | MXFP4 | 4× TP | Off PP / MTP-3 TG | 2048 | 5418.9 | 296.66 | BF16 prefill |
| Kernel 6f2cbef | MXFP4 | 4× TP | MTP-3 | 8192 | - | 318.41 | Single sequence |

**Verified highlights**

- The frozen 196-slot test used q6all dense weights, eight CPU threads and an 8704-token window. Each length ran once per mode. MTP matched 128/128 IDs but lost speed at both lengths. No KL was recorded for this test.
- The 203-slot audit saw 47096 CPU misses with MTP versus 27381 without. Host load mattered. Candidate MTP ranged from 46.80 to 59.02. In the later packaged test, both modes matched their respective references on 400/400 IDs.
- The CUDA 12.6 series used an 8704-token window and no vector. Maximum mean KL against BF16 was 0.0059 / 0.0066 / 0.0063 / 0.0077 on one through four cards. The separate layer-split and TP runs differed in warmup and arithmetic.

**Quick command**

```sh
bin/tundra serve --config nano.json
```

## DeepSeek-V4.1-Flash

[1214 GSQ-RCO pack](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · 763.2B MoE, six of 384 routed experts active per layer. The Tundra profile streams experts from NVMe and uses a separate Engram table.

| Configuration | Quant | GPUs / Topology | Speculation | Context | Prefill (PP) | Decode (TG) | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Tundra 1214 profile | IQ2_XXS | NVMe | - | - | - | - | Kernel and I/O tests only |
| Maya, stock | Maya-XS | 4× + RAM | - | 32K | 1626 | 33.7 | 64K window, text only |
| Maya, tuned | Maya-XS | 4× + RAM | - | 32K | 2642 | 57.2 | 256K window, Vision on |
| Maya, stock / tuned | Maya-XS | 4× + RAM | - | 4K | - | 31.3 / 55.1 | Short context |
| Maya, stock / tuned | Maya-XS | 4× + RAM | - | 128K | 1153 / 2649 | - | Separate long-context runs |
| Maya, stock / tuned | Maya-XS | 4× + RAM | - | 248K | - | - | Prompt time 219 / 103 s |
| Maya, chunk test | Maya-XS | 4× + RAM | - | 4K | 910 / 1543 | - | Before / after smaller chunks |
| Maya, fresh code | Maya-XS | 4× + RAM | DSpark | - | - | 21.6 / 49 | Before / after tuning |
| Maya, file edit | Maya-XS | 4× + RAM | Lookup | - | - | 97 | Rewrite |
| Maya, service | Maya-S | 4× split | DSpark | - | - | 70.1 | Session replay 720 s |
| Maya, service | UD-IQ3_S | 4× split | DSpark | - | - | 53.6 | Session replay 992 s |
| Maya, prefill | - | 4× split | - | 32K | 430 / 2199 | - | Separate stock / tuned series |
| 1017, long prompt | - | 4× | - | 500K | 1804 | 39.7 | 512K window |

**Verified highlights**

- Tundra passed 96/96 Q8 matrix-vector cases, including 12 tensor-core cases. Engram passed 32/32 split and 32/32 contiguous reads with 32 direct-I/O cross-checks. The full checkpoint was unavailable for the audit.
- The [Maya-XS comparison](https://x.com/superalesha/status/2114402413742362907) used different context limits and image settings. The [500K run](https://x.com/superalesha/status/2115845365446439273) used revision 1017. Neither establishes 1214 throughput.
- The four-card Maya service kept 7392 of 15744 experts in VRAM, with 92.7 GB pinned in RAM. The CPU handled decode misses. The shipped Tundra runner rejects `--cvec`.

**Quick command**

```sh
bin/tundra serve --config dsv41.json --offload nvme
```

## Engine subsystem microbenchmarks

| Subsystem | Test | Measurement | Scope |
| --- | --- | --- | --- |
| ParallelismEngine | TP1 / TP2 / TP4, BF16 head | 590.08 / 386.05 / 330.18 µs | 3072 × 120832 head, eight rows |
| ParallelismEngine | TP1 / TP2 / TP4, Q6_K head | 567.33 / 367.23 / 218.85 µs | Both formats matched 4096/4096 top choices and scores, zero logit bit differences |
| ParallelismEngine | Direct / butterfly reduction | TP2 65.62 / 64.55 µs, TP4 211.50 / 128.36 µs | Butterfly 8.12 / 4.08 GB/s respectively |
| ParallelismEngine | flash_next, TP4 | Butterfly 126.11 µs, BF16 / Q6_K 336.35 / 220.86 µs | 4096/4096 per head |
| ParallelismEngine | EP2 / hybrid 2×2 | 64/64 Hy4.1 IDs / 0 corrupt iterations in 20 | Separate model and hybrid stress tests |
| RamCpuLane | AVX2, Q8_0 / Q6_K | 0.069 / 0.193 ms, 48.18 / 13.39 GB/s | EPYC, default threads, synthetic 2048 → 512 → 2048 |
| RamCpuLane | Q5_K / Q4_K / Q3_K | 0.150 / 0.138 / 0.136 ms | 14.39 / 12.81 / 9.95 GB/s |
| RamCpuLane | IQ4_XS / IQ3_S / IQ3_XXS | 0.120 / 0.222 / 0.170 ms | 13.94 / 6.09 / 7.10 GB/s |
| ExpertPredictorGPU | Two CUDA streams | DMA completed in 0.163 ms during a 43.965 ms compute spin | Earlier serialized result 49.770 ms |
| N-gram lookup | Qwen3.8 direct reads | 119222 and 116392 rows/s | Two probes, separate builds |
| Runtime abliteration | Qwen4 `--cvec` | CLI and environment 16/16 identical, 16/16 changed versus off | Steering intentionally changes output |
| Runtime abliteration | Glimmer INT4 `--cvec` | +1.2–1.3% / +1.5–2.4% per round | 1× / 2×, scale 1.0, layers 1–51 |

The Q8_0 fixture also measured 0.188–0.514 ms in a separate five-trial series (median 0.219 ms, 15.23 GB/s). The fastest result is sensitive to host load. These tests time individual operations.

### SpillGate and CUPTI

The trace recorded 35529 launches. All 353 active project kernels had zero spill loads or stores across 35207 launches. The remaining 322 launches used 12 external cuBLASLt kernels with unknown spill counts. This trace did not cover Inkling.

## Notes and caveats

- These are Linux x86_64 measurements on Ampere `sm_86`. They do not establish Windows speed or performance on other GPUs. The host was shared. Results span builds and power limits.
- In HTTP checks, cold requests reused zero tokens. Repeats reused 1131/1136 on Qwen4, 227/228 on Glimmer and 76/78 on Nano. All three distinguished two images, called a weather tool and separated reasoning from answers. Nano used automatic CPU Vision. The other two used GPU Vision.
- For a comparison, record the binary and weight hashes, topology, power limit, CUDA libraries, exact command, cache state, prompt IDs and output lengths. Alternate the reference and candidate in ABBA order. Compare IDs, KL tails, acceptance and peak memory alongside rates.
- The original single-card runs used binaries with SHA-256 prefixes `e9c5a5be71fe` (Qwen4), `60c58574e7a6` (Glimmer) and `586780ea8915` (Nano). See the [original measurements](https://github.com/alesha-pro/Tundra/blob/2a9c13ae1ca2b25dd52c6f0bf4ea1ecca507bc67/downstream/docs/BENCHMARKS.md), [hardware guide](HARDWARE.md) and [build checks](BUILDING.md).
- See the [optimization case studies](https://github.com/alesha-pro/inference-optimization-playbook/tree/8ae16c8eb924a9e4c3d4547f40b173d616104b35/cases) for the earlier engine comparisons. The source checkout includes `tools/ampere-gate release.json --output results.json`.
