<!-- SPDX-License-Identifier: MIT -->
# KVarN and Precision Tail on Ampere, 2026-12-29

The 138 configurations below compare KV formats against each model's FP16 cache. At 4096 input tokens the final Qwen4 ABBA runs showed 20.27% lower prefill throughput for KVarN4 vs q4_0 and 26.14% lower for KVarN6 vs INT8. The release gates remain open. The last section preserves the earlier Commit 6 measurements and their original scope.

## Commit ledger

Tundra 0.2.0 on Windows 11 Pro with two RTX 3090 cards, driver 616.56. The ledger gives source history. The performance and feature logs include pre-commit working trees. Their parent commits identify the starting points. The matrix hashes below identify the actual runners.

~~~text
Base  707f71c93308abefd6117e05a21f1f6649328f1d Bump version to 0.2.0
   1  58d5b2068109abc2776344fa707ba6f8de3dd9f6 [Engine] Add shared KVarN codec spec, deterministic encoder, and unit tests
   2  0d4b95766e1fce9b673d2dd92221e3f2810a8eba [Engine] Add KVarN and Precision Tail support for tundra (q4_lite and flash_next)
   3  1ed0c99272f2e28dffbdb941a1b3ebff7956c976 [Engine] Add KVarN and Precision Tail support for Muse-Glimmer (tundra-glimmer and sm86)
   4  4757d1c14250297cb91e14ab4dcab8a0e7cb0cac [Engine] Add KVarN and Precision Tail support for NemoChonk Nano (portable and sm86)
   5  7b866b1826bb644bc55d04a3fdccca85c6f08a62 [TUI] Add KVarN and Precision Tail CLI, serve, config, and Prometheus telemetry support
   6  ec8ad067929281afd9541cc5460b06a736ab0f70 [Benchmark] Add KVarN and Precision Tail verification and 2xRTX 3090 benchmark report
   7  9ebb880cf73cd5c90b4f114257cff73b3c64aa35 [Engine] Optimize QSA KVarN decode and prefill kernels via grouped heads and epilogue WHT
   8  c4065913eeff9ef44831737ba42306a0a7708d59 [Engine] Add multi-slot, multi-GPU layer-split, MTP, and elastic VMM support for Track A KVarN/PT
   9  bab04fbadc33aee5bbfece9607dd40f5a89903b4 [Engine] Add multi-GPU, multi-slot, elastic VMM, and streaming full-logit export for Glimmer KVarN/PT
  10  ce688954347b65320e9e837bde90da32321073be [Engine] Add genuine FP16 KV cache and streaming teacher-forced logit export for NemoChonk
~~~

## Commit 7 performance measurements

The final unprofiled Qwen4 runs replace the earlier diagnostic rates for throughput comparisons. At 4096 input tokens both KVarN codecs lost prefill and decode throughput. The kernel measurements below cover only one stage of attention.

### Nsight Compute on Qwen4

Source: build-win-q4/stage-a-perf-evidence.txt, orig-run and final-run captures in build-win-q4/nsight. The baseline starts at ec8ad0679. The final run includes grouped heads and the Walsh-Hadamard transform in the epilogue. Device 0, sm_86. The filter selects a single partial kernel at each skip count. Launch 30 covers eight queries and launch 44 covers one. Duration excludes merge and the rest of the model.

~~~text
ncu --section LaunchStats --section SpeedOfLight --section Occupancy --section WarpStateStats -k "regex:.*partial.*" -s <30 or 44> -c 1 build-win-q4/Release/kv_ext_qsa_test.exe
~~~

|Skip / query count|Grid x block before|Grid x block after|Before us|After us|Change us|Speedup|Registers/thread before / after|Occupancy % before / after|Memory throughput % before / after|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|30 / 8|(32,16,8)x(32,1,1)|(32,2,4)x(512,1,1)|503.14|84.03|-419.11|5.99x|175 / 80|10.59 / 33.24|12.84 / 9.30|
|44 / 1|(32,16,1)x(32,1,1)|(32,2,1)x(256,1,1)|274.75|49.02|-225.73|5.60x|175 / 80|5.39 / 16.64|3.32 / 3.29|

The separate Nsight Systems prefill capture (prefill.nsys-rep, 4096 IDs, KVarN4 PT0*, one generated token) attributed 586.291 ms across 1280 partial launches (28.2% of GPU kernel time), 30.625 ms across 1280 merges (1.5%) and 83.080 ms across 320 encode_slice launches (4.0%). This diagnostic preceded the final captures.

### Qwen4 unprofiled ABBA

Use the FINAL ABBA block in the same evidence file. STRATA_GATE_ROWS was unset. Qwen4-35B-A3B UD-IQ4_XS used the direct pack, both GPUs, 4096 local and 6144 remote experts, direct PLE and mapped experts. With 384 or 4096 input IDs the runner timed 383 or 4095 prefill tokens and generated 64 tokens. Each cell lists both observations and their arithmetic mean in tok/s. Change is B relative to A. Two runs per arm leave substantial uncertainty.

~~~text
tundra.exe --pack build-win-q4/c6/q/pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --gpu 0,1 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4/c6/q<SIZE>.txt --max-context 4608 --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --prefill 512 --spec 2 --pcie-frac 0 --suffix-draft 0 --lookup-max-t 0 --max-new 64 --greedy --kv-tail 0 --kv-type <CODEC>
~~~

|Input|A|B|Phase|A1 / A2 / mean|B1 / B2 / mean|Change|
|---|---:|---:|---:|---:|---:|---:|
|384|q4_0|kvarn4|Prefill|348.38 / 336.19 / 342.285|344.98 / 323.71 / 334.345|-2.32%|
|384|q4_0|kvarn4|Decode|55.63 / 56.67 / 56.150|55.83 / 58.04 / 56.935|+1.40%|
|384|int8|kvarn6|Prefill|361.83 / 335.93 / 348.880|346.60 / 359.31 / 352.955|+1.17%|
|384|int8|kvarn6|Decode|57.55 / 58.27 / 57.910|56.28 / 56.79 / 56.535|-2.37%|
|4096|q4_0|kvarn4|Prefill|2089.22 / 2000.41 / 2044.815|1618.03 / 1642.73 / 1630.380|-20.27%|
|4096|q4_0|kvarn4|Decode|53.56 / 53.58 / 53.570|49.00 / 52.78 / 50.890|-5.00%|
|4096|int8|kvarn6|Prefill|2182.58 / 2188.52 / 2185.550|1622.31 / 1606.20 / 1614.255|-26.14%|
|4096|int8|kvarn6|Decode|54.67 / 54.46 / 54.565|50.58 / 51.10 / 50.840|-6.83%|

KVarN4 decode at 4096 ranged from 49.00 to 52.78 tok/s. The short-input KVarN4 decode gain falls within the observed variation. Neither pair establishes a default-path speedup. Both geometries passed 4/4 targeted CTests and the local seven-kernel sm_86 stack checks.

## Commits 8 to 10 on Windows

### Track A, Qwen4 and Flash-Next

Commit 8 evidence comes from build-win-q4/stage-b-multi-evidence.txt. The parity and control sections compare emitted IDs. The final serve logs record draft acceptance. Qwen4 used KVarN4 PT128, greedy, context 4608, prefill 512, spec 2, no lookup or suffix drafts, 32 pool workers, no host worker, direct PLE, mmap and zero adaptive swaps. The single GPU used 4096 expert slots. The split used layers 0-19 and 20-39 with the neutral profile. Its SHA-256 was 2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c.

|Placement|Requests|MTP vs greedy IDs|Drafts accepted by call or batch|
|---|---|---:|---|
|GPU 0|GEN 12 + 12|24/24|4/7, 5/6|
|Layer split|GEN 12 + 12|24/24|5/6, 5/6|
|GPU 0, two slots|BGEN 16 + 12, then 8|36/36|11/15, 3/4|
|Layer split, two slots|BGEN 16 + 12, then 8|36/36|12/14, 1/6|

The split batch prefix test reused 270 tokens and accepted 10/16 then 3/4 proposals. Cross-placement output changed. On the first 12-token request, solo and split differed at zero-based indices 10-11. The matched-profile KVarN4 control differed at 7-11 and INT8 at 9-11. The second request matched in each case. Only comparisons within a placement support speculative parity.

Single-GPU elastic VMM started with 40 MiB mapped at context 16384, init 128 and step 256. The 8192-token request grew to 14976 cells with zero expert slots surrendered and generated 12 tokens. The runner rejected --kv-resident 256, tree verification, and --kv-grow with either batching or layer split with exit 2.

Qwen4 and Flash-Next each passed 6/6 targeted CTests, including three snapshot variants, QSA, codec and KV type. Both devices passed partial and zero acceptance and slot isolation. Across 45 QSA comparisons per geometry, the largest reported absolute errors were 4.17233e-07 on Qwen4 and 4.76837e-07 on Flash-Next. Each geometry passed 140 CPU/CUDA byte comparisons. Both seven-kernel libraries passed the local resource check. The live split, MTP and growth runs above used Qwen4 only.

### Track B, Muse-Glimmer 1.5 30B

Commit 9 evidence comes from build-win-glimmer/stage-c-multi-evidence.txt. The live runs used UD-Q5_K_M, chunk 128 and temperature zero. Unless specified, the cache was KVarN4 PT128 at context 4096.

|Case|Observed result|
|---|---|
|269 prompt IDs, one vs two GPUs|32/32 identical IDs. Single rank 17.97 GiB, dual ranks 8.86 and 9.42 GiB.|
|Fixed vs elastic, context 32768 on elastic, init 256|32/32 identical IDs. Elastic reported 102.0 MiB vs 163.7 MiB logical.|
|15232 prompt IDs, elastic|118 sealed groups require 2114560 bytes per side, beyond the initial 2 MiB. Generated IDs 220 and 30. Growth inferred from the boundary.|
|Two distinct prompts, two slots|45.57 tok/s aggregate, 22.79 per slot, p95 step 46.25 ms. Outputs differed as expected for distinct inputs.|
|Streaming vs legacy logits|8 x 202048 finite FP32 values, 6465536 bytes. Maximum absolute difference 0 on all eight rows.|
|Native FP16 DFlash-2 Q4_K_M vs greedy, 126 input IDs|32/32 identical IDs. Reported 14.04 vs 25.38 tok/s in single runs.|
|Guarded DFlash-2 Q4_K_M vs greedy, K6/V4, 126 input IDs|32/32 identical IDs. Reported 4.29 vs 23.56 tok/s in single runs.|

The guard matters. Temporary TC16 diagnostics used the same first 11 generated IDs at position 136. The signed margin for IDs 394 and 20972 changed from +0.415001 to +0.062298 in native FP16 and from +0.666121 to -0.111434 in K6/V4 as width changed from 1 to 16. The latter flipped the winner on generated token 12. Only 11/32 positions matched in the temporary unguarded K6/V4 run. Unguarded parity and full-speed draft verification remain open.

The targeted Glimmer test passed on independent slot commit and rollback on both GPUs, D128 CPU/GPU bytes at 2-8 bits, global and SWA prefill, split decode and collapse. The two local objects had zero stack/local users across 1094 and 1 kernels. Streaming needs one 808192-byte row of logits. Peak process memory was not sampled.

### Track C, Mistral 5 NemoChonk Nano

Commit 10 evidence comes from build-win-nano/stage-d-fp16-evidence.txt. The portable GGUF runner used UD-Q8_K_XL, GPU blocks 0-20 and 21-39, CPU threads 32, overlap 1, context 32768, chunk 512, temperature zero, the Q8_0 MTP sidecar and BF16 index. With genuine IEEE FP16 KV, four prompt IDs and 515 forced tokens produced 540016640 bytes (515 x 262144 finite FP32 logits). Row zero matched last_logits.bin byte for byte.

|Elastic cache|Prompt / generated|Mapped / capacity MiB|MTP accepted|Prefill / decode tok/s|
|---|---:|---:|---:|---:|
|KVarN4 PT128, init 128, numeric IDs|257 / 16|61.094 / 180.820|0/8|370.42 / 51.06|
|FP16, counting chat|27 / 32|54 / 360|20/31|66.37 / 82.35|
|KVarN4 PT128, init 128, sequence chat|313 / 32|61.094 / 180.820|16/32|399.24 / 68.43|

These are separate smoke tests with different prompts. They establish neither greedy ID parity nor multi-slot serving on Nano. Six targeted CTests passed. Direct GPU checks covered IEEE FP16 append, split and MQA16 against FP32, sparse tile boundaries, K6/V4 PT128 split attention, BF16 index isolation and graph replay. The local resource scan found zero stack/local violations among 38 portable, 34 sm86, 38 codec test and 35 sm86 test functions. The sm86 executable SHA-256 was d145a5e5dd275d5f2f8fc4ded8548a33f80e8ab8bb7368bda4ee2da7208c97c7. Its CUDA test ran separately from portable GGUF inference.

### Remaining verification

Each stage recorded a Windows pytest retry with 205 passed, 6 skipped and one failure in downstream/ci/test_modular_cmake.py::test_ampere_closure_and_gate_wiring. The license logs flag public punctuation in docs/KVARN_PRECISION_TAIL_PLAN.md. The focused tests above do not resolve the earlier full-suite failures. Linux x86_64 builds and packaged GPU runs, Linux Glimmer sm86, Nano sm86 Safetensors inference, ampere-pair CI SpillGate, HIP, SYCL, Metal, Golden-36 and full regression and parity gates remain unverified.

## Full KLD matrices against same-build FP16 KV

The four matrices contain 138 configurations including four self-checks. Each uses the same quantized model weights and runner for its reference and candidates. Every FP16 self-check gave zero KL and 100% top-1 agreement. Compare rows within a model. Tokenizers, vocabulary sizes, prompts and continuation lengths differ.

WikiText-2 raw wiki.test.raw SHA-256 is 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08. Each run used terminal/tools/strata_tokenizer.py on plain text with parse_special=False, no template or inserted tokens, and a byte round trip. ID hashes cover little-endian int32 arrays. Frozen IDs start at zero and concatenate the prompt and forced continuation. Runner and FP16 output hashes are SHA-256. The recorded worktree HEAD for all four matrices was ce688954347b65320e9e837bde90da32321073be.

KL is the full-vocabulary sum of P_ref times log(P_ref / Q_candidate) per position in nats, with FP64 reductions. Percentiles use linear interpolation. SE is sample standard deviation divided by the square root of the position count. Adjacent tokens can be correlated. Top-1 compares argmax IDs with FP16. PPL exponentiates mean forced-token NLL. Delta NLL subtracts the FP16 mean from the candidate mean. PT0* retains the open KVarN group. KV MiB describes cache allocation, excluding model weights. Seconds include runner loading and exclude scoring. These single runs are quality measurements.

For Qwen4 and Flash-Next the raw KVarN buffer field reports nominal FP16 capacity. The table uses the payload size from engine/src/core/layer.cpp and kv_ext_runtime.cpp. Per QSA layer, symmetric tiles use (context / 128) x 4 x 2 x (768 + 2048 x bits) bytes. The ring uses 2048 x (PT + 256) bytes for KVarN, 2048 x (PT + 128) for other nonzero tails and zero for vanilla PT0. Qwen4 has 10 such layers and Flash-Next has 12. Allocator padding and scratch are excluded.

KVarN4 at PT1024 reduced mean KL relative to PT0* on all four slices. Flash-Next top-1 stayed at 120/128 for all three KVarN4 settings. Shorter tails did not always help. For example, Glimmer KVarN4 mean KL rose slightly at PT128.

### Muse-Glimmer 1.5 30B UD-Q5_K_M (39 rows)

One RTX 3090, default mmap, context 8192, prompt 7936, 256 forced IDs, prefill chunk 512, temperature 0, no draft. The jobs runner streamed FP32 logits. At PT0 the non-KVarN rows use FP16 SWA. At PT2048 the sliding window collapses to native_exact. The table gives requested KV and actual SWA.

Source: build-win-glimmer/kld_matrix/glimmer_kld_results.json. Each logit export contained 256 x 202048 finite FP32 logits.

~~~text
Full IDs      b8747a3ec2bd2dec27b517e406d0f9d7664d11ce9b579770fcc31807cc154510
Frozen IDs    961a319945eecc37409ccbd16e895321033eedbe714ee201eb36e81df509014f
Prompt IDs    721fa707ddfbab6f80c8dfe341eadf09cf88b189cf30bb8181f775a2ef90d8df
Forced IDs    f428b440e22e3cf963b7b2d1d271ea066065f12f1ccec2426e134d453d2012a0
Runner        9e753dab57a76d171232512f6b7b7b3c41f069024e01f5a0764444e019ad62d1
FP16 logits   d8d8ff9feab96c2dc5750a2b03c1fbb99410b5bcdca5d6f281ee42b8a1f28b90
Results JSON  eecde8f12c27130228ad7a1d2af9220e15ec7c5fb4ca84c42e016809c8627aff
~~~

|KV|SWA|PT|Mean KL|Median|P90|P95|P99|Max|SE|Top-1|Ref PPL|PPL|Delta NLL|KV MiB|s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|fp16|fp16|PT0|0|0|0|0|0|0|0|100.00000%|3.1088417|3.1088417|0|201.5|40.638279|
|bf16|fp16|PT0|0.0010497129|0.000312472|0.0025744559|0.0052631547|0.0096834972|0.013678553|0.00012086088|98.04688%|3.1088417|3.1055162|-0.0010702739|201.5|27.785651|
|q5_0|fp16|PT0|0.0022803889|0.00049351204|0.0060282101|0.012513278|0.023454524|0.045080873|0.00031504498|99.21875%|3.1088417|3.111678|0.00091192319|133.2|28.278021|
|q4_1|fp16|PT0|0.0046557803|0.00095919832|0.01231687|0.018574895|0.047371418|0.1164796|0.00074552266|95.70312%|3.1088417|3.1251719|0.0052390727|130|27.650504|
|nvfp4|fp16|PT0|0.0046863348|0.0012077812|0.010381065|0.02219011|0.049717303|0.10928911|0.00066564773|96.87500%|3.1088417|3.0866043|-0.0071786482|126.8|27.779555|
|fp8|fp16|PT0|0.0016952039|0.00039671302|0.0046306194|0.0073323892|0.013411964|0.034869166|0.00022271463|96.87500%|3.1088417|3.1231553|0.0045935835|152.8|27.729429|
|fp8|fp8|PT128|0.0016979675|0.00041786218|0.003964095|0.0075034549|0.012887352|0.061290428|0.00028353489|98.82812%|3.1088417|3.1154539|0.0021246361|182.4|118.13409|
|fp8|fp8|PT1024|0.0012551623|0.00038512921|0.0036282278|0.0058491496|0.010670553|0.024743399|0.00015636898|98.43750%|3.1088417|3.1001684|-0.0027937919|227.9|112.94214|
|q8|fp16|PT0|0.0015427944|0.00036018806|0.0035177078|0.0059167218|0.017916391|0.035079651|0.00023132054|98.04688%|3.1088417|3.1013192|-0.0024226438|152.8|27.765367|
|q8|q8_0|PT128|0.0018449336|0.00033327654|0.0033428891|0.006227586|0.016045452|0.096598155|0.0004499261|97.26562%|3.1088417|3.1071587|-0.00054148641|182.4|113.08658|
|q8|q8_0|PT1024|0.0013919702|0.00028775329|0.0039378364|0.0058600108|0.014048244|0.020426654|0.00017330365|98.04688%|3.1088417|3.0967923|-0.003883375|227.9|109.33767|
|q4|fp16|PT0|0.0046872|0.0010094462|0.011146878|0.024706435|0.040673799|0.11805914|0.00067328603|98.04688%|3.1088417|3.1230395|0.0045565264|126.8|28.230232|
|q4|q4_0|PT128|0.0044674459|0.0011313195|0.010221103|0.018723607|0.052060004|0.11653347|0.00066596239|97.26562%|3.1088417|3.1359065|0.0086680802|127.2|103.11733|
|q4|q4_0|PT1024|0.0027200873|0.00062856424|0.0067516034|0.012455763|0.023472322|0.058349256|0.00034235745|99.21875%|3.1088417|3.1197487|0.003502232|172.7|103.50465|
|kvarn2|kvarn2|PT0*|0.28868328|0.088218738|0.84243381|0.97730864|2.4697073|3.3113978|0.029688456|77.73438%|3.1088417|3.867726|0.21841654|87|94.317112|
|kvarn2|kvarn2|PT128|0.22713174|0.047846335|0.58261224|0.84275585|2.3041277|5.3897066|0.03371339|79.29688%|3.1088417|3.8305477|0.20875759|93.5|95.879984|
|kvarn2|kvarn2|PT1024|0.066614161|0.011909616|0.21140613|0.33780902|0.55979147|0.95964919|0.0081228944|91.40625%|3.1088417|3.2868102|0.055667338|139|99.429705|
|kvarn3|kvarn3|PT0*|0.019203197|0.0031076464|0.045611467|0.086467998|0.14849977|0.90469803|0.0039036117|95.70312%|3.1088417|3.1418066|0.010547769|98.9|97.971964|
|kvarn3|kvarn3|PT128|0.02330743|0.002676656|0.04877877|0.063185364|0.17170864|1.3694125|0.007059965|94.53125%|3.1088417|3.1420977|0.010640437|105.4|98.888053|
|kvarn3|kvarn3|PT1024|0.0087083763|0.002147092|0.022342747|0.047118275|0.087645763|0.11717789|0.001097235|95.70312%|3.1088417|3.1382648|0.0094198375|150.9|100.91783|
|kvarn4|kvarn4|PT0*|0.004731648|0.0012160768|0.012811451|0.0199642|0.04696899|0.089890178|0.00063863009|96.87500%|3.1088417|3.1246001|0.0050560812|110.9|101.02566|
|kvarn4|kvarn4|PT128|0.0048003462|0.0010806627|0.0091797693|0.020955142|0.053376785|0.17058888|0.00086419891|96.09375%|3.1088417|3.1157099|0.0022068081|117.4|101.47874|
|kvarn4|kvarn4|PT1024|0.003137659|0.00064778036|0.008459081|0.011983812|0.034936503|0.10987847|0.00054152859|97.65625%|3.1088417|3.1373424|0.0091258599|162.9|102.25867|
|kvarn5|kvarn5|PT0*|0.002221293|0.00047182345|0.0063277624|0.0087149488|0.020524361|0.042046064|0.00028906016|97.26562%|3.1088417|3.1225197|0.0043900488|122.9|104.9215|
|kvarn5|kvarn5|PT128|0.0021078409|0.00047238705|0.0050589408|0.0090506724|0.023188565|0.031548214|0.00027311967|98.43750%|3.1088417|3.1151824|0.0020374803|129.4|104.89368|
|kvarn5|kvarn5|PT1024|0.0016781865|0.00039565412|0.0045447067|0.0080840997|0.013416854|0.033564436|0.0002079715|98.43750%|3.1088417|3.1274319|0.0059619725|174.9|103.78884|
|kvarn6|kvarn6|PT0*|0.0015431531|0.00039960961|0.0037670544|0.0059291228|0.016406322|0.028355863|0.00020682116|98.04688%|3.1088417|3.0960152|-0.0041343522|134.9|108.59821|
|kvarn6|kvarn6|PT128|0.0014228157|0.00038489837|0.0032673364|0.0051423643|0.013812554|0.01900617|0.00017160041|97.65625%|3.1088417|3.0979525|-0.0035088101|141.4|108.31084|
|kvarn6|kvarn6|PT1024|0.0012756262|0.00029697568|0.0036491856|0.0049827703|0.01060105|0.020833803|0.00014810227|96.87500%|3.1088417|3.1191145|0.0032989441|186.9|104.89924|
|kvarn7|kvarn7|PT0*|0.0016888764|0.00034979644|0.0037442168|0.0054078175|0.017687118|0.079843031|0.00035802064|97.65625%|3.1088417|3.1015514|-0.0023477834|146.9|112.27458|
|kvarn7|kvarn7|PT128|0.0011756606|0.00034559385|0.0034285384|0.0054912743|0.0084638043|0.0099250677|0.00011786358|98.04688%|3.1088417|3.1047759|-0.0013086568|153.4|111.87902|
|kvarn7|kvarn7|PT1024|0.0016253954|0.00040372358|0.0035084773|0.0073595016|0.020564321|0.044887965|0.00026276379|98.04688%|3.1088417|3.1019605|-0.0022158719|198.9|108.16095|
|kvarn8|kvarn8|PT0*|0.0013165205|0.00030920561|0.0037595066|0.00644091|0.011986286|0.020186433|0.00015724214|98.43750%|3.1088417|3.1137503|0.0015776731|158.9|115.65535|
|kvarn8|kvarn8|PT128|0.0013715744|0.00035146467|0.0039684096|0.0059380645|0.011994396|0.016371537|0.00014802037|98.04688%|3.1088417|3.1093006|0.00014760755|165.4|115.05496|
|kvarn8|kvarn8|PT1024|0.0011573119|0.00029342763|0.0028583578|0.0043536251|0.014336401|0.015264425|0.00014203003|98.82812%|3.1088417|3.0988175|-0.0032296129|210.9|110.53619|
|kvarn4|native_exact|PT2048|0.0017030202|0.00041339588|0.0043134657|0.0067023352|0.016685116|0.027691484|0.00021558298|97.26562%|3.1088417|3.122811|0.0044833429|190.9|102.20142|
|kvarn6|native_exact|PT2048|0.0016025632|0.00032358369|0.0034837527|0.0049670929|0.017818684|0.062219819|0.00030509748|97.65625%|3.1088417|3.097946|-0.0035108996|203.9|103.53802|
|q4|native_exact|PT2048|0.0023507429|0.00044848213|0.00471145|0.009141216|0.020687031|0.10263161|0.00046322281|97.65625%|3.1088417|3.1234229|0.004679262|191.8|102.53668|
|q8|native_exact|PT2048|0.0014272023|0.00035008602|0.0036591328|0.0059939019|0.016765148|0.023912991|0.00019385738|98.04688%|3.1088417|3.1073214|-0.00048912963|217.8|105.92635|

### Qwen4-35B-A3B UD-IQ4_XS (35 rows)

Two RTX 3090 cards, direct pack, context 16384, prompt 16128, 256 forced IDs. Fixed uniform placement used 4096 local and 6144 remote experts.

The runner read prompt IDs with --tokens-file and forced IDs with --spec-follow. STRATA_GATE_ROWS captured FP32 logits. No MTP, DFlash or --stop-eos. KV capacity includes tile headers and allocated rings. The command below takes --kv-type and --kv-tail from each row.

~~~text
C:\Users\anbee\projects\Tundra\build-win-q4\Release\tundra.exe --pack C:\Users\anbee\projects\Tundra\build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 6144 --pool-workers 32 --no-host-worker --ple-io direct --mmap-experts --greedy --adapt-swaps 0 --prefill 512 --spec 2 --tokens-file C:\Users\anbee\projects\Tundra\build-win-q4\kld_matrix\prompt.ids --spec-follow C:\Users\anbee\projects\Tundra\build-win-q4\kld_matrix\cont.ids --max-context 16384 --max-new 256
~~~

Source: build-win-q4/kld_matrix/qwen4_kld_results.json. Each logit export contained 256 x 248320 finite FP32 logits.

~~~text
Full IDs      e0847dfdf2218cba0f786294f70732f1dc28e42723752e477cf640a298da9072
Frozen IDs    144ad3036ab7e7a93238484cfc1920d2a0458b53d0fac043f1fb59d1db8c3c3e
Prompt IDs    756cffbe6a3f4c1daea08509469b652796f8b8d1f3302e537a25e3461498086e
Forced IDs    71158e596180fcdd2b9e55ff8941622c136a7525c6b70d327018420de3bdd957
Runner        94ab5d516150d73b2c75af4305db6db19b471cdb5570bcbd65f988092d9b7e4c
FP16 logits   4fcd07fcd3f1323c08a432b4d4d95a00c700f30da95cb11d3f19bb3e0811a4b7
Results JSON  80ddf8119e4d93bb493645b543612727eea0620dd6e5b635c1fff369f801e55d
~~~

|KV|PT|Mean KL|Median|P90|P95|P99|Max|SE|Top-1|Ref PPL|PPL|Delta NLL|KV MiB|s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|fp16|PT0|0|0|0|0|0|0|0|100.00000%|4.4903206|4.4903206|0|320|45.71648|
|bf16|PT0|0.010557861|0.0036092527|0.029212133|0.044578137|0.10356423|0.17100332|0.0012674899|96.48438%|4.4903206|4.486768|-0.00079147935|320|22.453343|
|fp8|PT0|0.010730426|0.0043699571|0.026660537|0.042439193|0.086642405|0.14243262|0.0011685131|95.70312%|4.4903206|4.5142763|0.0053207807|165|23.920836|
|fp8|PT128|0.012721655|0.0037518841|0.032818079|0.052644705|0.11950225|0.24984093|0.0016692019|96.48438%|4.4903206|4.5154382|0.0055781349|170|26.38502|
|fp8|PT1024|0.011561885|0.0040053252|0.031348362|0.04503326|0.10912238|0.17176629|0.0013374177|96.48438%|4.4903206|4.4920528|0.00038568391|187.5|25.91575|
|int8|PT0|0.010058038|0.0035266038|0.028835321|0.038659334|0.068071234|0.14696531|0.0010840618|96.48438%|4.4903206|4.5366962|0.010274926|165|21.524407|
|int8|PT128|0.0094418412|0.003711277|0.025084718|0.044215805|0.070016628|0.10914235|0.00098679456|98.04688%|4.4903206|4.5216161|0.0069453657|170|26.440289|
|int8|PT1024|0.0098994228|0.0033973754|0.021151066|0.03718339|0.10504909|0.17952367|0.0012665651|96.09375%|4.4903206|4.5097334|0.0043139409|187.5|25.541463|
|q4_0|PT0|0.019288835|0.0055633073|0.048767417|0.08661822|0.20932497|0.31605434|0.0025139481|95.70312%|4.4903206|4.5264158|0.0080063134|90|22.804471|
|q4_0|PT128|0.014940115|0.0052931217|0.034322333|0.054789061|0.15227487|0.32303039|0.0019913227|95.70312%|4.4903206|4.4696542|-0.004613065|95|25.261819|
|q4_0|PT1024|0.016658573|0.0038020788|0.033843961|0.072522884|0.20609294|0.37374343|0.0026454962|94.53125%|4.4903206|4.4703034|-0.0044678131|112.5|24.449883|
|k8v4|PT0|0.018160752|0.005263404|0.041663849|0.080627819|0.12876258|0.87428569|0.0037527594|97.65625%|4.4903206|4.477396|-0.0028824733|127.5|22.348249|
|k8v4|PT128|0.013139975|0.0039487787|0.033646194|0.055166668|0.13004537|0.19600996|0.0015883598|96.09375%|4.4903206|4.4878755|-0.00054467825|132.5|25.65213|
|k8v4|PT1024|0.013096102|0.0036662997|0.03313014|0.05177656|0.12773972|0.30987334|0.0017794255|95.31250%|4.4903206|4.4293947|-0.013661158|150|25.291799|
|kvarn2|PT0*|0.091430059|0.029810861|0.18814108|0.41178908|0.75878639|2.5909127|0.013756136|87.50000%|4.4903206|4.6860357|0.042662859|52.5|24.317978|
|kvarn2|PT128|0.088326461|0.031565123|0.21985664|0.36802394|0.83328876|1.5639247|0.011272034|89.84375%|4.4903206|4.7759279|0.061664174|55|24.616087|
|kvarn2|PT1024|0.065330459|0.016709449|0.1335244|0.26449507|0.5425524|1.6814434|0.010532555|92.18750%|4.4903206|4.7303436|0.052073735|72.5|25.077693|
|kvarn3|PT0*|0.028464359|0.010439914|0.07694538|0.11066706|0.27991676|0.51685004|0.0033974742|94.14062%|4.4903206|4.542436|0.011539328|72.5|24.622559|
|kvarn3|PT128|0.027540206|0.0092946069|0.067109177|0.087505249|0.31467542|0.77562225|0.0041416434|94.53125%|4.4903206|4.472431|-0.0039919975|75|24.860918|
|kvarn3|PT1024|0.023256181|0.0066648177|0.055517596|0.083340833|0.18409105|0.87443633|0.0040267345|94.53125%|4.4903206|4.5886995|0.021672543|92.5|24.620443|
|kvarn4|PT0*|0.018750245|0.0052399671|0.043668581|0.065239791|0.14892192|0.82215834|0.0035516371|94.92188%|4.4903206|4.5259512|0.0079036633|92.5|24.516919|
|kvarn4|PT128|0.017493707|0.0054866653|0.037335248|0.083157994|0.12957479|0.36050691|0.0021705128|94.92188%|4.4903206|4.5116827|0.0047460865|95|24.322511|
|kvarn4|PT1024|0.012631425|0.0044895731|0.031782836|0.048878311|0.12111414|0.19250159|0.0014944007|96.09375%|4.4903206|4.4843154|-0.0013382568|112.5|25.003087|
|kvarn5|PT0*|0.012932984|0.0044048484|0.030859293|0.055708137|0.090607969|0.40340389|0.0019257751|95.70312%|4.4903206|4.5270196|0.0081396846|112.5|25.151088|
|kvarn5|PT128|0.013489108|0.0043111573|0.032279532|0.05250083|0.091955687|0.48978591|0.0022908677|96.87500%|4.4903206|4.5152496|0.0055363616|115|24.779778|
|kvarn5|PT1024|0.012876019|0.0043785479|0.028751021|0.04820924|0.10403207|0.38361488|0.0020563804|96.87500%|4.4903206|4.4291837|-0.013708791|132.5|25.127316|
|kvarn6|PT0*|0.013080721|0.0038384431|0.03440631|0.049027853|0.091168504|0.51750821|0.0022479785|95.70312%|4.4903206|4.5093833|0.0042363036|132.5|24.881907|
|kvarn6|PT128|0.012893252|0.003742249|0.028832453|0.049655804|0.14660622|0.34649795|0.0019448134|95.31250%|4.4903206|4.5536369|0.014002138|135|24.339056|
|kvarn6|PT1024|0.011546965|0.0032131831|0.030676976|0.047564251|0.10253931|0.19409995|0.0014402783|95.31250%|4.4903206|4.5654793|0.016599395|152.5|25.102222|
|kvarn7|PT0*|0.0097660853|0.0035575383|0.026671361|0.049036618|0.078437402|0.097215277|0.00099537229|96.87500%|4.4903206|4.5269646|0.0081275518|152.5|24.480354|
|kvarn7|PT128|0.010426216|0.002937152|0.030238362|0.047728317|0.081579967|0.11071237|0.0010668732|95.70312%|4.4903206|4.5543392|0.01415634|155|24.914493|
|kvarn7|PT1024|0.0095756169|0.0034856262|0.028326799|0.039414183|0.060023341|0.1093469|0.00091405423|97.26562%|4.4903206|4.4709606|-0.0043208251|172.5|24.584542|
|kvarn8|PT0*|0.010358049|0.0032935351|0.027347193|0.047232946|0.092396652|0.12652781|0.0011222649|96.48438%|4.4903206|4.5021862|0.0026389914|172.5|25.056735|
|kvarn8|PT128|0.012106091|0.0039253968|0.036899995|0.052319468|0.094877575|0.1308744|0.0012704649|94.92188%|4.4903206|4.5234795|0.0073573912|175|24.610251|
|kvarn8|PT1024|0.0099487442|0.0035455654|0.025207511|0.039153969|0.094687262|0.12511776|0.0010774181|96.09375%|4.4903206|4.4779174|-0.0027660296|192.5|25.037227|

### Mistral 5 NemoChonk Nano UD-Q8_K_XL (32 rows)

Two RTX 3090 cards, context 8192, prompt 4097, 4095 forced IDs. Tekken plain IDs matched the native encoder. Split 21, expert slots per MoE 342/512 and 395/512, 16 GiB expert budget per GPU, CPU threads 32, overlap 1, chunk 512, temperature 0, promotion, profiling, elastic allocation and MTP off. KV includes the BF16 index.

Source: build-win-nano/kld_matrix/nano_kld_results.json. Each logit export contained 4095 x 262144 finite FP32 logits.

~~~text
Full IDs      8e5aaf6ec233e2567545505800a7598701d380b917c45f18c3678e83cb0dca32
Frozen IDs    b62f1a63b9022dacee543992fc49a7f103d64fbbdca7853db7c04a26b6c6cf88
Prompt IDs    4fef7652747e6314c8fd6f990181e47771bd313d7932732436e459899b9a7bc1
Forced IDs    f46fd55df21ca3a31a745365ecaa1e6b4bc6ce274b6f577feb41bb310a27958d
Runner        e5e495039584cebac5c8b581e20bd39479e659fa5dc986305ddeda8262102cf3
FP16 logits   7d02f896a2b2c59a9e7ba72340607f4aa12e0c351f1099dface008483223bf37
Results JSON  acfb130ec1cdd0236bdb7fef773d7912d3b12000cff0dbd0189cc532e68af05b
~~~

|KV|PT|Mean KL|Median|P90|P95|P99|Max|SE|Top-1|Ref PPL|PPL|Delta NLL|KV MiB|s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|fp16|PT0|0|0|0|0|0|0|0|100.00000%|6.5347935|6.5347935|0|80|77.513437|
|bf16|PT0|0.00063882277|0.00022546455|0.0014468739|0.0024630947|0.0065898503|0.050665195|2.769863e-05|99.09646%|6.5347935|6.5280474|-0.0010328582|80|61.052604|
|fp8|PT0|0.00088370771|0.00034845644|0.0019795047|0.0030313868|0.0084303134|0.098934714|3.929031e-05|98.55922%|6.5347935|6.5345633|-3.5228999e-05|48|61.363252|
|fp8|PT128|0.00074778496|0.00028087081|0.0017762255|0.0027997572|0.0079660251|0.029104443|2.5864494e-05|98.53480%|6.5347935|6.5380454|0.0004975068|53|61.220652|
|fp8|PT1024|0.0006888116|0.00025975215|0.0015385678|0.0025984488|0.0066720015|0.03899136|2.6735254e-05|98.80342%|6.5347935|6.5330467|-0.00026733639|60|60.875111|
|q8_0|PT0|0.0005995793|0.00022044456|0.0013867776|0.0022209997|0.0064250512|0.033346119|2.2737875e-05|99.04762%|6.5347935|6.5314368|-0.00051378746|50|60.924973|
|q8_0|PT128|0.00062704704|0.00021613481|0.0014062433|0.0022872176|0.006350531|0.10897973|3.5244627e-05|98.92552%|6.5347935|6.5299861|-0.00073593212|55|60.806881|
|q8_0|PT1024|0.00062815087|0.00022253029|0.0014183865|0.0024055997|0.006853639|0.042994048|2.4991335e-05|98.94994%|6.5347935|6.5352752|7.3719798e-05|62|60.525991|
|q4_0|PT0|0.0023168667|0.00091498146|0.0049434004|0.0079576123|0.02055027|0.29506209|0.00012436794|97.85104%|6.5347935|6.5384889|0.00056534767|34|60.24618|
|q4_0|PT128|0.0016107716|0.00061736977|0.0036853712|0.0057730652|0.015078666|0.16276265|7.1031303e-05|98.29060%|6.5347935|6.5356491|0.00013093283|39|60.283221|
|q4_0|PT1024|0.0010945857|0.00041447201|0.002491457|0.003834335|0.011094505|0.10772026|4.7393107e-05|98.43712%|6.5347935|6.5326392|-0.00032971234|46|61.644009|
|kvarn2|PT0*|0.035615667|0.012168497|0.079503109|0.13248392|0.36149728|2.1275311|0.0013923139|92.72283%|6.5347935|6.7520065|0.032698976|31.09375|60.438335|
|kvarn2|PT128|0.029209508|0.0096398364|0.066497018|0.10629194|0.32704292|1.9785683|0.0012401548|93.38217%|6.5347935|6.702508|0.025341043|31.945312|60.330014|
|kvarn2|PT1024|0.017467986|0.0052489562|0.036539546|0.059300982|0.18594907|2.4386655|0.0009924755|94.84737%|6.5347935|6.6458615|0.016853591|37.90625|61.236454|
|kvarn3|PT0*|0.0068471274|0.0023816897|0.015161477|0.023382245|0.066885211|1.0060371|0.00039600035|96.45910%|6.5347935|6.5769867|0.0064359489|35.34375|61.234208|
|kvarn3|PT128|0.005586504|0.0020483224|0.012782939|0.020560611|0.050458797|0.72101237|0.00027168259|96.89866%|6.5347935|6.5664663|0.004835083|36.132812|60.043819|
|kvarn3|PT1024|0.0034742896|0.0012544452|0.0077632381|0.012690368|0.032930677|0.49475462|0.00018168799|97.70452%|6.5347935|6.5488716|0.0021520115|41.65625|61.141939|
|kvarn4|PT0*|0.0020672379|0.00085597931|0.0047584985|0.0079018428|0.019194516|0.16010076|7.3327808e-05|97.87546%|6.5347935|6.5439454|0.0013995103|39.59375|61.047365|
|kvarn4|PT128|0.0019032214|0.00070665785|0.0042445845|0.0066286109|0.018249033|0.16970608|8.5725254e-05|98.09524%|6.5347935|6.5355334|0.00011321921|40.320312|61.064805|
|kvarn4|PT1024|0.001383746|0.00054571941|0.003125018|0.0053009363|0.01464564|0.081485868|4.8140908e-05|98.55922%|6.5347935|6.5307074|-0.0006254804|45.40625|60.135797|
|kvarn5|PT0*|0.0010271958|0.00040403394|0.0023033767|0.0037944818|0.0098181765|0.047112959|3.851377e-05|98.73016%|6.5347935|6.5410064|0.00095029629|43.84375|60.919664|
|kvarn5|PT128|0.00097613371|0.00037490939|0.0021996113|0.0036403474|0.01120544|0.041423827|3.5277924e-05|98.51038%|6.5347935|6.5359771|0.00018110966|44.507812|60.647145|
|kvarn5|PT1024|0.0007979163|0.00031074933|0.0017422005|0.0028913584|0.0074754992|0.055924845|3.2508493e-05|98.82784%|6.5347935|6.5294907|-0.00081180426|49.15625|60.283041|
|kvarn6|PT0*|0.00069989156|0.00026599423|0.0015860819|0.00259582|0.006814667|0.050313533|2.7513895e-05|98.87668%|6.5347935|6.5365087|0.00026243517|48.09375|60.421288|
|kvarn6|PT128|0.00072959757|0.00025471291|0.0016776155|0.0027838884|0.008250699|0.04638498|2.7698402e-05|98.87668%|6.5347935|6.5331438|-0.00025247854|48.695312|60.674652|
|kvarn6|PT1024|0.00067705749|0.00024426484|0.0014874459|0.0024747036|0.0075896634|0.052548505|2.8021713e-05|98.70574%|6.5347935|6.5375085|0.00041539344|52.90625|60.597263|
|kvarn7|PT0*|0.00064371581|0.00024096295|0.0014701945|0.0023570332|0.0065645252|0.049598889|2.5101185e-05|98.92552%|6.5347935|6.5326738|-0.0003244155|52.34375|61.423076|
|kvarn7|PT128|0.00065996964|0.00023155526|0.0014399443|0.0024994645|0.0069697602|0.051401177|2.7564957e-05|98.85226%|6.5347935|6.5340852|-0.00010839718|52.882812|60.216063|
|kvarn7|PT1024|0.00068099615|0.00021716245|0.0014733275|0.0025508478|0.0073877929|0.050121917|3.1739671e-05|99.12088%|6.5347935|6.5374291|0.00040324247|56.65625|60.930582|
|kvarn8|PT0*|0.00064676942|0.0002203043|0.0014420712|0.0024329754|0.0072795349|0.054747321|2.7570123e-05|98.97436%|6.5347935|6.5375484|0.00042148239|56.59375|60.514317|
|kvarn8|PT128|0.00062649362|0.00021301728|0.0013861485|0.0022932322|0.0065305257|0.086299201|3.129476e-05|98.80342%|6.5347935|6.5318863|-0.00044497881|57.070312|60.577724|
|kvarn8|PT1024|0.00061379691|0.0002239581|0.0014460425|0.0023561213|0.0056130741|0.055233392|2.4690657e-05|98.80342%|6.5347935|6.5358176|0.00015670131|60.40625|60.690786|

### Qwen3.8-Flash-Next UD-IQ4_XS (32 rows)

Two RTX 3090 cards, 87.24 GiB across four GGUF shards. The compat-bf16 pack in build-win-q4/c6/f/pack keeps experts and the PLE table in the shards. Context 8192, prompt 8064, 128 forced IDs. The fixed 4096 maximum-blob budget yielded 4780 local slots. All rows used those slots and 9216 remote experts under the uniform 24576-pair ranking. The runner warned about CPU oversubscription and reported 32 participating threads. No FP8 row.

The runner read prompt IDs with --tokens-file and forced IDs with --spec-follow. STRATA_GATE_ROWS captured FP32 logits. No MTP, DFlash or --stop-eos. KV capacity includes tile headers and allocated rings. The command below takes --kv-type and --kv-tail from each row.

~~~text
C:\Users\anbee\projects\Tundra\build-win-flash\Release\tundra.exe --pack C:\Users\anbee\projects\Tundra\build-win-q4\c6\f\pack --native C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --ple-gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 9216 --pool-workers 32 --no-host-worker --ple-io direct --mmap-experts --greedy --adapt-swaps 0 --prefill 512 --spec 2 --tokens-file C:\Users\anbee\projects\Tundra\build-win-flash\kld_matrix\prompt.ids --spec-follow C:\Users\anbee\projects\Tundra\build-win-flash\kld_matrix\cont.ids --max-context 8192 --max-new 128
~~~

The FP16 export ran once. Each file contained 127139840 bytes. Each candidate was scored, checked and deleted before the next run. The final audit recomputed the statistics from per-position records, checked the common command and reference hash, and read back the JSON and Markdown before deleting the reference.

Source: build-win-flash/kld_matrix/flash_kld_results.json. Each logit export contained 128 x 248320 finite FP32 logits.

~~~text
Full IDs      e0847dfdf2218cba0f786294f70732f1dc28e42723752e477cf640a298da9072
Frozen IDs    961520d17b3c3511c843f481e643e8a32867e6d72fdc7bb58ba45cf06943f928
Prompt IDs    306267c92a502f3c7cdc96eabb83fa80db7734979b0446bd83b8d54af0b1ee41
Forced IDs    f86707fce29d9f6e3bd1fcf0464f3846b11612b770df8fce6a4c95c196036dc1
Runner        6836f9817d05a905090248e49cee9a75b3f8cfbae1d790f31d676f61961f415f
FP16 logits   334af438622227f6993d539fbd6ae5b84aea736f07d98983234a2a62fa89da89
Results JSON  a85ef812e8897facbe0ff762f0bb24f4cd3a95510ce012730d5fff9d47332e82
~~~

|KV|PT|Mean KL|Median|P90|P95|P99|Max|SE|Top-1|Ref PPL|PPL|Delta NLL|KV MiB|s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|fp16|PT0|0|0|0|0|0|0|0|100.00000%|4.4968389|4.4968389|0|192|130.27835|
|bf16|PT0|0.0037907018|0.0019605628|0.0083233402|0.015807936|0.028609305|0.036018009|0.00050602885|94.53125%|4.4968389|4.564314|0.014893549|192|76.714132|
|int8|PT0|0.0052194839|0.0018962225|0.011418972|0.0197855|0.03851992|0.097304428|0.00095050648|94.53125%|4.4968389|4.5510244|0.011977673|99|77.630557|
|int8|PT128|0.0041950591|0.0021474343|0.0091878834|0.015331365|0.031611768|0.035299064|0.00056162533|96.87500%|4.4968389|4.6386308|0.031044553|105|79.695296|
|int8|PT1024|0.0047723107|0.0028008997|0.012325024|0.016748952|0.030569709|0.059454053|0.00065392819|93.75000%|4.4968389|4.5214948|0.0054679556|126|77.72303|
|q4_0|PT0|0.013680406|0.0064356563|0.034589152|0.045619547|0.093527096|0.13613895|0.0017116683|93.75000%|4.4968389|4.5963916|0.021896885|54|76.691202|
|q4_0|PT128|0.0097774875|0.0049800113|0.019458706|0.031559707|0.067272458|0.22859422|0.001995076|94.53125%|4.4968389|4.5531714|0.012449322|60|82.157173|
|q4_0|PT1024|0.0074262979|0.0034380367|0.017533463|0.028565415|0.052693329|0.095608226|0.0010726012|97.65625%|4.4968389|4.5880822|0.020087421|81|83.138633|
|k8v4|PT0|0.010965899|0.0049342305|0.022461847|0.033378793|0.084966175|0.2398825|0.0021804196|93.75000%|4.4968389|4.5173552|0.0045520055|76.5|74.950637|
|k8v4|PT128|0.006916198|0.0042613595|0.013490363|0.023716278|0.055155356|0.096802925|0.0010278052|94.53125%|4.4968389|4.5749118|0.017212741|82.5|74.876365|
|k8v4|PT1024|0.0085017395|0.0041813532|0.017015358|0.021678727|0.092699456|0.17296687|0.0016621066|96.09375%|4.4968389|4.6157822|0.026106665|103.5|79.108812|
|kvarn2|PT0*|0.099442386|0.047676483|0.25415608|0.43274025|0.72747741|1.0328171|0.014205966|89.84375%|4.4968389|4.6009865|0.022896046|34.5|76.619888|
|kvarn2|PT128|0.094031686|0.036768436|0.20437236|0.3263157|1.2166532|1.5613688|0.018340673|92.18750%|4.4968389|4.7254107|0.049579794|37.5|84.772866|
|kvarn2|PT1024|0.055665823|0.020366669|0.10265825|0.19889302|0.75465956|0.92451445|0.010874167|92.18750%|4.4968389|4.6101362|0.02488272|58.5|77.09729|
|kvarn3|PT0*|0.022362728|0.009695844|0.057328347|0.092858346|0.14826994|0.23331141|0.003063048|92.18750%|4.4968389|4.709242|0.046152267|46.5|76.881477|
|kvarn3|PT128|0.022739988|0.012356845|0.058802434|0.086055814|0.12145466|0.19991024|0.0027156023|94.53125%|4.4968389|4.6267394|0.02847771|49.5|84.121716|
|kvarn3|PT1024|0.012521575|0.0057706385|0.029597091|0.041324094|0.084462025|0.14091865|0.0016709645|93.75000%|4.4968389|4.5248068|0.0062001916|70.5|76.484932|
|kvarn4|PT0*|0.015386686|0.0080691271|0.042533915|0.057782849|0.068422964|0.075696519|0.0016332443|93.75000%|4.4968389|4.6583283|0.035281974|58.5|75.387321|
|kvarn4|PT128|0.011393605|0.0044255982|0.025148013|0.04901149|0.12247401|0.1329068|0.001945186|93.75000%|4.4968389|4.598094|0.022267183|61.5|76.771928|
|kvarn4|PT1024|0.0076877607|0.0039041422|0.01647078|0.030041293|0.068750253|0.075543344|0.0011465831|93.75000%|4.4968389|4.5579203|0.013491753|82.5|76.542552|
|kvarn5|PT0*|0.0061255728|0.0026585955|0.013521462|0.019887001|0.03235065|0.09461495|0.00092487276|95.31250%|4.4968389|4.5622071|0.014431845|70.5|82.248228|
|kvarn5|PT128|0.0056263166|0.0027981327|0.012571606|0.020062608|0.054813302|0.062976995|0.00085492593|94.53125%|4.4968389|4.5562818|0.013132215|73.5|80.877095|
|kvarn5|PT1024|0.0053064477|0.0027603683|0.012919704|0.017635491|0.046902885|0.058057649|0.0007439193|95.31250%|4.4968389|4.5841307|0.019225801|94.5|75.216786|
|kvarn6|PT0*|0.0077454647|0.0030848561|0.013070038|0.019174912|0.1408475|0.18626936|0.0020349358|95.31250%|4.4968389|4.5994759|0.022567685|82.5|79.229225|
|kvarn6|PT128|0.0056814647|0.0024230891|0.010342439|0.023304592|0.067383975|0.10330014|0.0011088823|96.09375%|4.4968389|4.55478|0.012802551|85.5|74.517518|
|kvarn6|PT1024|0.0055579886|0.0020958762|0.014638696|0.024087204|0.041406046|0.054034256|0.00079354923|92.18750%|4.4968389|4.6089054|0.024615704|106.5|75.528785|
|kvarn7|PT0*|0.0040622344|0.0019691001|0.0091453645|0.014274536|0.026854273|0.047233554|0.00055783847|96.87500%|4.4968389|4.5661024|0.015285282|94.5|76.043103|
|kvarn7|PT128|0.005539941|0.00276819|0.012602644|0.02040939|0.036437605|0.10307756|0.00097405146|94.53125%|4.4968389|4.5423048|0.010059859|97.5|75.508907|
|kvarn7|PT1024|0.0053593367|0.0022986051|0.011549482|0.018019658|0.046988515|0.074583281|0.00087832879|94.53125%|4.4968389|4.5383072|0.0091793922|118.5|73.703876|
|kvarn8|PT0*|0.0058165602|0.0023712614|0.010719061|0.020983819|0.043784681|0.13474796|0.0012035504|94.53125%|4.4968389|4.5534783|0.012516709|106.5|75.273102|
|kvarn8|PT128|0.0046903592|0.0021867209|0.010456646|0.015855218|0.027571009|0.09264656|0.00083130325|96.09375%|4.4968389|4.6152404|0.025989265|109.5|80.538583|
|kvarn8|PT1024|0.0049097244|0.0023726643|0.010448056|0.018180387|0.027307761|0.07881297|0.00077451652|94.53125%|4.4968389|4.5580508|0.013520399|130.5|75.01633|

### Disk cleanup

After scoring, a recursive check found zero .f32 files in each kld_matrix directory under build-win-glimmer, build-win-q4, build-win-nano and build-win-flash. Drive C had 248028688384 bytes free (230.99 GiB) at that check.

## Commit 6 historical verification

**Partial verification. The release gates are not green.** All four Windows GGUF targets generated tokens. Both 4096-token retrieval checks succeeded. Qwen4 restored byte-identical logits at two boundaries. Glimmer DFlash passed all four 32-token comparisons at position 128. Some KL and speed results missed their thresholds. Full CTest and both pytest selections failed. The model window ran from about 07:02:30 to 07:27:30 local time, including loading. Results below are limited to the named cases.

### Environment and provenance

Host inventory supplied for this run: Windows 11 Pro, Ryzen 9 9950X (16 cores, 32 threads), 93.67 GiB RAM. Local nvidia-smi identified two GeForce RTX 3090 cards (sm_86, 24576 MiB each, WDDM, driver 616.56, 269 W limits). CUDA driver API 13.4, nvcc 13.3.73. Existing Windows Release binaries, no independent proof of the source revision embedded in each artifact. No executable from the base was measured.


SHA-256, bytes and path, including all model shards and both sidecars.

```text
109a6570b756089cb885d54c37ba2d921fbe89a0e7c9f12d0e02d8cb08ece768 69173248 build-win-q4\Release\tundra.exe
96ccb5c8748c6de88b10b4c931789d62a6a80dd6a4988d921eab2cd9dfca02b3 62619136 build-win-flash\Release\tundra.exe
16e6ec8e10cb9c9117f728424f8da89d02ac7da48d87d5bac94f3bb147b95a5e 10621952 build-win-glimmer\Release\tundra-glimmer.exe
8f795463c28ac650e97ef2a87d4a8e3268e838d13872c26dfb5839ad80cb2db3 4930560 build-win-nano\nemochonk\Release\tundra-nemochonk.exe
48d8a63a1e7fe7b869f1aadf2dc4b6ff0464ba24472a04b11e21244cbef8098a 6277120 build-win-nano\nemochonk\Release\tundra-nemochonk-sm86.exe
0a292cbe7fdcb31387ec326d616850b3381642e9ae948b3cb2f04637964d6603 39727 engine\tests\qwen4\data\doc_corpus.txt
513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c 20516282464 E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 11520258240 E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
522167651d54599f1531eff28071d08617be6128256eb2079afae07f0662f349 19194299168 E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf
93ff23a08e5cd7501f24fa16f5b415d5807d0175e04edd3ed6a7a41b601a4eef 10946618 C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
13d5dc8b93d039e4cfade5a9af7037f10c97f7ec4e53f75bd2e9ae34aae54aeb 49604491008 C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf
f6b9b5934908a2043732269dd740155d0f921d0763a1dcdd3452246311651f87 15256783680 C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf
5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36 28800138432 C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf
6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392 49963182176 C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
9186494fce5b6b12c1dd8a3dfc8ce05d28cc10bd8b6d5e82c95be21d1b286c26 8061577568 C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf
06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9 1883987232 E:\models\Muse-Glimmer-1.5-30B-GGUF\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce 3530492736 C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

### Repository checks

Local evidence is under build-win-q4/c6/ in this worktree. Each run ID maps to <ID>.log (combined output). The command ledger below gives chronological order. The logs are ignored build artifacts. They are available for local review only.


```text
check_no_ggml sources: 73 files carry provenance wording, 0 problem(s)
```


```text
build-win-q4/Release/tundra.exe: bytes CLEAN; cuobjdump (4481 device functions) CLEAN
no MMQ symbol in 1 of 1 files
```


```text
build-win-flash/Release/tundra.exe: bytes CLEAN; cuobjdump (4191 device functions) CLEAN
no MMQ symbol in 1 of 1 files
```


```text
build-win-glimmer/Release/tundra-glimmer.exe: bytes CLEAN; cuobjdump (2523 device functions) CLEAN
no MMQ symbol in 1 of 1 files
```


```text
build-win-nano/nemochonk/Release/tundra-nemochonk.exe: bytes CLEAN; cuobjdump (286 device functions) CLEAN
no MMQ symbol in 1 of 1 files
```


```text
build-win-nano/nemochonk/Release/tundra-nemochonk-sm86.exe: bytes CLEAN; cuobjdump (429 device functions) CLEAN
no MMQ symbol in 1 of 1 files
```


```text
warning: unable to access 'C:\Users\anbee/.config/git/ignore': Permission denied
modular check: decommissioned=ok cleanroom=ok layering=ok paths=ok (11140 files)
```


```text
mark-16 on #0369A1 ink 5.93:1 PASS
mark-dark on #0B1220 ice 11.23:1 accent 8.74:1 deep 6.76:1 shade 12.61:1 ink 17.09:1 PASS
mark-light on #F8FAFC ice 3.91:1 accent 5.67:1 deep 7.23:1 shade 9.90:1 ink 17.06:1 PASS
wordmark-dark on #0D1117 ice 11.35:1 accent 8.83:1 deep 6.83:1 shade 12.75:1 ink 17.27:1 PASS
wordmark-dark on #0B1220 ice 11.23:1 accent 8.74:1 deep 6.76:1 shade 12.61:1 ink 17.09:1 PASS
wordmark-light on #FFFFFF ice 4.10:1 accent 5.93:1 deep 7.56:1 shade 10.35:1 ink 17.85:1 PASS
wordmark-light on #F8FAFC ice 3.91:1 accent 5.67:1 deep 7.23:1 shade 9.90:1 ink 17.06:1 PASS
social-preview on #F8FAFC ice 3.91:1 accent 5.67:1 deep 7.23:1 shade 9.90:1 ink 17.06:1 PASS
social-preview on #F8FAFC line 9.90:1 PASS
social-preview on #FFFFFF chip 5.93:1 PASS
ci OK
release OK
```

The initial license scan returned 1. Final report checks use python tools/check_no_ggml.py --sources, python downstream/sync/modular_check.py, python downstream/ci/validate.py and python downstream/gate/check_licenses.py. See final0.log through final3.log. The only initial FAIL line was:

```text
FAIL docs/KVARN_PRECISION_TAIL_PLAN.md: public punctuation
```

#### Full Release CTest suites

CTest includes missing executables in its failed totals. Counts below separate them from tests that ran. Selected errors include missing quant_parity.exe and spec_admission_default reporting no such file or directory.

Build|Passed|Failed|Not run|Skipped|CTest summary
---|---|---|---|---|---
q4 | 10 | 25 | 595 | 3 | 2% tests passed, 620 tests failed out of 633
flash | 10 | 22 | 583 | 3 | 2% tests passed, 605 tests failed out of 618
glimmer | 3 | 27 | 579 | 3 | 1% tests passed, 606 tests failed out of 612
nano | 8 | 24 | 568 | 3 | 2% tests passed, 592 tests failed out of 603

gate9

```text
212/633 Test #212: conversation_snapshot_test ....................   Passed    0.82 sec
213/633 Test #213: conversation_snapshot_test_ckpt_async .........   Passed    2.69 sec
214/633 Test #214: conversation_snapshot_test_ckpt_vram_slots ....   Passed    2.62 sec
326/633 Test #326: kv_ext_qsa_test ...............................   Passed    0.51 sec
327/633 Test #327: kv_kvarn_test .................................   Passed    0.26 sec
431/633 Test #431: no_mmq_symbols ................................   Passed  130.78 sec
604/633 Test #604: cuda_spill_guard ..............................***Skipped   1.09 sec
```

gate10

```text
208/618 Test #208: conversation_snapshot_test ....................   Passed    0.91 sec
209/618 Test #209: conversation_snapshot_test_ckpt_async .........   Passed    2.66 sec
210/618 Test #210: conversation_snapshot_test_ckpt_vram_slots ....   Passed    2.75 sec
316/618 Test #316: kv_ext_qsa_test ...............................   Passed    0.61 sec
317/618 Test #317: kv_kvarn_test .................................   Passed    0.24 sec
421/618 Test #421: no_mmq_symbols ................................   Passed  114.76 sec
589/618 Test #589: cuda_spill_guard ..............................***Skipped   1.06 sec
```

gate11

```text
302/612 Test #302: kv_ext_qsa_test ...............................***Not Run   0.00 sec
303/612 Test #303: kv_kvarn_test .................................***Not Run   0.00 sec
407/612 Test #407: no_mmq_symbols ................................***Failed    0.04 sec
580/612 Test #580: cuda_spill_guard ..............................***Skipped   0.05 sec
598/612 Test #598: glimmer_kv_ext_test ...........................   Passed    0.67 sec
```

gate12

```text
295/603 Test #295: kv_ext_qsa_test ...............................***Not Run   0.00 sec
296/603 Test #296: kv_kvarn_test .................................***Not Run   0.00 sec
400/603 Test #400: no_mmq_symbols ................................***Failed    0.04 sec
568/603 Test #568: cuda_spill_guard ..............................***Skipped   0.05 sec
585/603 Test #585: nc_kv_kvarn_test ..............................   Passed    1.13 sec
586/603 Test #586: nc_kv_test ....................................   Passed    0.01 sec
590/603 Test #590: nc86_kv_cuda_test .............................   Passed    0.11 sec
```

The CUDA QSA test in engine/tests/cuda/kv_ext_qsa_test.cu checks byte-equal attention output after save/restore at E=127,128,129,255,256,257 and rejects corrupted images. It also exercises session restore at 129. Glimmer allocation checks in engine/src/glimmer/glimmer_kv_ext_test.cu require zero groups on local layers for collapse.

All four cuda_spill_guard entries skipped. The q4 LastTest.log reported 35 disallowed entries in strata_kernels.lib and 22 in strata_pf_own.lib before cuobjdump failed on strata_pf_fp4.lib. No zero-spill claim or attribution to a particular change.

#### Python suites

```text
FAILED tools/ampere_gate/test_brand.py::test_cpp[False] - FileNotFoundError: ...
FAILED tools/ampere_gate/test_brand.py::test_cpp[True] - FileNotFoundError: [...
FAILED tools/ampere_gate/test_brand.py::test_arch_conflict[env] - assert (1 a...
FAILED tools/ampere_gate/test_brand.py::test_arch_conflict[cache] - assert (1...
FAILED tools/ampere_gate/test_check_ptxas_spills.py::test_windows_tools - Ass...
FAILED downstream/sync/test_sync_rehearsal.py::test_selected_checks_run_alone
ERROR downstream/hy41/test_direct.py::test_cvec[1] - FileNotFoundError: [WinE...
ERROR downstream/hy41/test_direct.py::test_cvec[3] - FileNotFoundError: [WinE...
============ 6 failed, 190 passed, 14 skipped, 2 errors in 24.25s =============
```


```text
FAILED terminal\serve\test_modular_env.py::Hy41::test_every_control_vector_reaches_the_engine
FAILED terminal\serve\test_modular_env.py::Hy41::test_the_variables_alone_do_the_same
================== 2 failed, 134 passed, 41 skipped in 5.25s ==================
```

Observed failures include missing tools, the Ninja preset failing before architecture validation, Windows symbol demangling, the modular output prefix assertion and Hy41 drive-qualified paths versus POSIX paths.

### Inputs and measurement method

Qwen4 used a direct pack. Flash-Next preparation first refused Q8_0 projections, then succeeded with --compat-bf16 (195 tensors, 1.20 GiB, expert and PLE bytes unchanged). The local GGUF reader maps type 42 to Q2_0 for blk.8.ffn_down_exps.weight and blk.10.ffn_down_exps.weight on shard 2.

The fixture source is engine/tests/qwen4/data/doc_corpus.txt. Extract ASCII words, digits, periods and commas from the first 12000 decoded characters with [a-zA-Z0-9.,]+ and join runs with one space. Map spaces to U+0120 and greedily take the longest GGUF vocabulary entry of up to 24 characters, with no chat wrapper. Cycle the IDs and truncate to the stated length. This is a deterministic token fixture, not a canonical BPE benchmark. See fixtures.py in the local evidence folder. SHA-256 below covers exact input bytes.

```text
a1d26dd224f9fd3249d6f0dff83969e200399510bf02f480b86f305e89ccf64b f112.txt
4cc12c2029d203d861a71df94045114e4fa654354370dcec4be36b38c213feb5 f16384.txt
fce5c873113a35b2b6cf2de0ec2eb74100e3505e82927467841d1ce8eb83d857 f2304.txt
718c879bab600af14de50e7f2a82f29a49ee7a8d5d58c9d01c6a283056aa9dbd f240.txt
06365e667507f866c22c15099b0f0e60a9d83d6c03ad8c80e52c0384a806e62e f384.txt
94f14d290c6ce033020cfbfde5e76786fe9b66a536c3d65206c8d166c53571dc f4096.txt
b40e2a414cb80ded649cc28ff0bd30d7bf2a2a1a41fa28abc73db87c6989a288 f640.txt
ecc5fbbd4e82a8c74c3d57991d625e20729dbdbfc4e3d5a47633311179268bc0 g112.txt
409a65ff5c8114525aed03a4d91b48117f0c1f00affffff79394b35b4ae4518f g16384.txt
e421a7e5957a40be24c1d914cb6ad893dfb158d522d7bcfded27c93cc0b159c8 g2304.txt
bb0a6b7b1c18df3a07cee15fecd7a31ee8dc137ab7dd524eac1eb46bcb279a72 g240.txt
ca8bbc6c69b1bc7ec369cf0d1695afd8b2c370daa7e69552641ed93e0c08786d g384.txt
a0f76c55bb9a49bb53c9a3d7623ceb4c1966bef4961765b3befa7ccfea61f9b7 g4096.txt
5d02721244dfba5bbc161b284dc4ae26cc5c0be053d8f28ddce2ab927ed3db14 g640.txt
7e369f8241924d39a253ad5e3ac8feea39ce5daca7c77da630811dbbc634ebfa jobs2304.jsonl
a71e797eef6cfbda204739fe139a888b63afcf722c0f476dad37a891ce2ca8f0 jobs640.jsonl
a8e484007a2177f16cfc8e1426087be357aa7e872da02e5370f35e038a6946c8 n112.txt
babeab6403a174a3cadc83e327fce01f438ccf46cec47a7759de7d87735afac2 n16384.txt
de9e7af7f28d77b51f7901e889dafbfc5810f5bb07ebd14a9c56207776f73ef3 n2304.txt
d32e47c8f2022fe6def5a5b51215692c0cfd358fd84087660c73b7693a188c2d n240.txt
89477c8143f3e48dce5003f43c98c09ef81ca4dc7601fa671655fcc36eb592f4 n384.txt
70e9ba504dbf5b03299c0da717ca85234fdc807154895ec47216783f5c271e4c n4096.txt
9c127c16613a014ed92afc54470c236b45aa2eb025bf8d03921757e9489cb473 n640.txt
a1d26dd224f9fd3249d6f0dff83969e200399510bf02f480b86f305e89ccf64b q112.txt
4cc12c2029d203d861a71df94045114e4fa654354370dcec4be36b38c213feb5 q16384.txt
fce5c873113a35b2b6cf2de0ec2eb74100e3505e82927467841d1ce8eb83d857 q2304.txt
718c879bab600af14de50e7f2a82f29a49ee7a8d5d58c9d01c6a283056aa9dbd q240.txt
06365e667507f866c22c15099b0f0e60a9d83d6c03ad8c80e52c0384a806e62e q384.txt
94f14d290c6ce033020cfbfde5e76786fe9b66a536c3d65206c8d166c53571dc q4096.txt
b40e2a414cb80ded649cc28ff0bd30d7bf2a2a1a41fa28abc73db87c6989a288 q640.txt
```

### Exact KL and top-1

tools/ampere_gate/kl_gate.py measure, natural logs, reference to candidate. PASS means mean KL < 0.01 on this sample only. Each Glimmer jobs file supplies the next 16 corpus tokens for teacher forcing. Scatter the complete 202048 logits by vocabulary ID after checking every ID appears exactly once per row. PT0 on KVarN denotes the implicit partial tile (PT0*). At context 640 PT2048 has no compressed history. The 2304 prompt exercises global compression. KV MiB is the fixed allocation reported by the engine at capacity 4608, not a sampled high-water mark. Savings are relative to the reference.


Run (K=640, KL=2304)|Rows|Mean KL|p95|Max|Top-1 fraction|KV MiB|Saved MiB|KL/MiB|Gate
---|---|---|---|---|---|---|---|---|---
g-K-fp16-0 | 16 | 0 | 0 | 0 | 1 | 214.5 | 0.0 | 0 | PASS
g-K-q8-0 | 16 | 0.00253715789 | 0.00741409019 | 0.0155316684 | 1 | 187.1 | 27.4 | 1.35604e-05 | PASS
g-K-fp8-0 | 16 | 0.0105778649 | 0.0345975719 | 0.0557734735 | 1 | 187.1 | 27.4 | 5.65359e-05 | FAIL
g-K-q4-0 | 16 | 0.0309312149 | 0.0833704046 | 0.132137208 | 1 | 172.5 | 42.0 | 0.000179311 | FAIL
g-K-kvarn6-0 | 16 | 0.00423876158 | 0.0134463247 | 0.0224311435 | 1 | 168.8 | 45.7 | 2.51111e-05 | PASS
g-K-kvarn4-0 | 16 | 0.0221489375 | 0.0599713099 | 0.0980605412 | 1 | 150.5 | 64.0 | 0.000147169 | FAIL
g-K-kvarn5-0 | 16 | 0.0109972762 | 0.037360522 | 0.0532612181 | 1 | 159.6 | 54.9 | 6.89052e-05 | FAIL
g-K-kvarn_k6v4-0 | 16 | 0.016320285 | 0.0525325617 | 0.143597471 | 1 | 159.6 | 54.9 | 0.000102257 | FAIL
g-K-q8-128 | 16 | 0.00232717219 | 0.0071604077 | 0.0144275677 | 1 | 231.0 | -16.5 | 1.00743e-05 | PASS
g-K-fp8-128 | 16 | 0.00773900662 | 0.0237654254 | 0.0408297002 | 1 | 231.0 | -16.5 | 3.35022e-05 | PASS
g-K-q4-128 | 16 | 0.0313529076 | 0.108523559 | 0.132189876 | 1 | 177.3 | 37.2 | 0.000176835 | FAIL
g-K-kvarn6-128 | 16 | 0.00262303649 | 0.00775565708 | 0.00951908164 | 1 | 175.3 | 39.2 | 1.49631e-05 | PASS
g-K-kvarn4-128 | 16 | 0.0178373483 | 0.0597506548 | 0.0702724894 | 1 | 157.0 | 57.5 | 0.000113614 | FAIL
g-K-kvarn5-128 | 16 | 0.0118609989 | 0.0505898758 | 0.0572044208 | 1 | 166.1 | 48.4 | 7.14088e-05 | FAIL
g-K-kvarn_k6v4-128 | 16 | 0.00341400366 | 0.0112193659 | 0.0182460501 | 1 | 166.1 | 48.4 | 2.05539e-05 | PASS
g-K-kvarn4-2048 | 16 | 0.00334482666 | 0.0105744143 | 0.0182716512 | 1 | 230.5 | -16.0 | 1.45112e-05 | PASS
g-KL-fp16-0 | 16 | 0 | 0 | 0 | 1 | 214.5 | 0.0 | 0 | PASS
g-KL-kvarn4-2048 | 16 | 4.84375105e-06 | 2.14293846e-05 | 2.20393511e-05 | 1 | 230.5 | -16.0 | 2.10141e-08 | PASS

Glimmer PT0: KVarN4 minus q4 is -0.00878228 mean KL. KVarN6 minus q8 is +0.00170160. Standard q4, q8 and fp8 leave SWA at fp16 here. The comparisons include the SWA policy.

### Hardware smoke and SWA

Glimmer has no CPU pool count option. OMP_NUM_THREADS=32 was set, but CPU worker use is unverified. The engine reports cpu_ffn=0/0. The runtime label and the separate allocator test support the collapse result. There is no direct per-layer tile counter in the CLI output.

```text
[glimmer] ready: arch=ampere kv_global=kvarn4(res=13/13,host_mib=0.0) kv_swa=native_exact kv_vram_mib=230.5(logical_mib=230.5) ctx=4608 parallel=1 chunk=1024 swa_ring=4224 draft=0(host_sel=0,ring=0) suffix=0 fp8_pf=0 nvfp4_pf=0 tile_mib=256 bp_head=1 gpu_emb=1 cpu_ffn=0/0 paged_pages=0
prompt=2304 generated=8 pp_s=9.6439 decode_s=0.4987 tok_s=14.04 wall_s=10.1426
```


```text
[nc]   GPU 0 PCIe H2D probe: 1.7 GB/s (CPU=32 thr) -> cold-expert GPU prefill OFF (CPU AVX2)
[nc]   GPU 1 PCIe H2D probe: 13.3 GB/s (CPU=32 thr) -> cold-expert GPU prefill OFF (CPU AVX2)
[nc] Loaded in 54.75s | CPU=32 thr (mxfp4=avx2-fma, sk=avx2) | FP8=0 KQ_lin=0 KQ_exp=0 SK=0 | P2P=0 | overlap=1 | promote=0 | MTP=0 | eprof=0 | kv=kvarn | chunk=1024
[nc] KV=kvarn index=bf16 kv_bytes=32251904 draft_kv_bytes=0 mapped=30.758 MiB capacity=30.758 MiB
[nc]   GPU 0 (NVIDIA GeForce RTX 3090, sm_86 BF16-TC, blocks 0..20): dense=3.48 GiB, kv+scratch=0.46 GiB, experts=14.99 GiB (321/512 slots/MoE = 62.7%)
[nc]   GPU 1 (NVIDIA GeForce RTX 3090, sm_86 BF16-TC, blocks 21..39): dense=4.62 GiB, kv+scratch=0.46 GiB, experts=14.97 GiB (370/512 slots/MoE = 72.3%)
[nc] pp: 384 tok in 1.083s (354.73 tok/s) | tg: 8 tok in 0.133s (52.73 tok/s) | VRAM expert hits: 66.6% (1306/1960, promos=0)
```

Nano smoke used a fixed 15 GiB cap per GPU. The initial Qwen launches both returned 2 with "unknown argument: generate". The Windows binaries take the options directly.

### Boundary parity and retrieval

Generated ID equality by position, PT128. s0 has no draft sidecar and s1 uses the listed draft. Start 112 crosses position 128. Start 240 crosses 256, where the first PT128 group can be sealed. The first 128 positions alone do not test compressed history.

Without sidecar|Draft|N|N draft|Equal|First difference
---|---|---|---|---|---
g-P112s0-kvarn4-128 | g-P112s1-kvarn4-128 | 32 | 32 | 32 | -
g-P112s0-kvarn6-128 | g-P112s1-kvarn6-128 | 32 | 32 | 32 | -
g-P112s0-kvarn_k6v4-128 | g-P112s1-kvarn_k6v4-128 | 32 | 32 | 32 | -
g-P112s0-q4-128 | g-P112s1-q4-128 | 32 | 32 | 32 | -
g-P240s0-kvarn4-128 | g-P240s1-kvarn4-128 | 32 | 32 | 32 | -
q-P240s0-kvarn4-128 | q-P240s1-kvarn4-128 | 32 | 32 | 32 | -


```text
speculation              29 rounds of 4, drafts accepted 3 of 6 (0.500), 1.10 tokens per round
suffix drafts            3 windows, drafts accepted 3 of 6
output  : 2318 6692 4106 292 58659 3569 2573 565 20530 12070 1579 24726 613 16 69 2306 1579 220 15 15 15 15 15 15 2306 10965 728 264 10482 4644 10965 728
```


```text
speculation              21 rounds of 5, drafts accepted 13 of 41 (0.317), 1.62 tokens per round
suffix drafts            2 windows, drafts accepted 1 of 5
output  : 2318 6692 4106 292 58659 3569 2573 565 20530 12070 1579 24726 613 16 69 2306 1579 220 15 15 15 15 15 15 2306 10965 728 264 10482 4644 10965 728
```

The retrieval fixture prepends "The secret color of the glacier is blue. Remember this fact. " and ends with " Question: What is the secret color of the glacier? Answer: The secret color of the glacier is". Trim the cycled corpus between these strings to fit 4096 tokens. At q=4095 and T=128, B(q)=3840. The answer token is inside the first 64 positions. One case per model, global layers only for Glimmer.


Run|Fact position (zero based)|Expected blue ID|Raw continuation|Hit
---|---|---|---|---
q-R4096-kvarn4-128 | 7 | 6105 | 6105 13 271 550 | 1
g-R4096-kvarn4-128 | 7 | 10950 | 10950 26 32237 544 | 1

### Qwen gate rows

The S2 retries returned 2 because the native IQ packs require --spec and --prefill. S3 and later runs supply both. Both runners reported 32 participating threads (17 unpinned), direct PLE reads and mmap. The pool warned about oversubscription. Flash-Next loaded and generated from the four shards. The runner reports actual cache sizes below. Placement is compared by slot counts, with swaps off.

Compare FP32 STRATA_GATE_ROWS with the same executable and FP16 KV. Each row contains 248320 logits. Check row argmax against emitted IDs. Score through the first differing token inclusive, then stop because greedy histories have diverged. The first-row column compares all formats on exactly one common prefix. Position matches against FP16 measure quantization drift and are distinct from greedy versus speculative parity. No NLL claim for free generation.


Run|Slots GPU0/1|Equal /32|Paired rows|KL row 1|Mean KL|p95|Max|Top-1|Buffer MiB
---|---|---|---|---|---|---|---|---|---
q-S3-kvarn4-128 | 4096/6144 | 8 | 9 | 0.10985665 | 0.041357719 | 0.087421312 | 0.10985665 | 0.88888889 | 90
f-S3-kvarn4-128 | 4780/9602 | 0 | 1 | 0.069013994 | 0.069013994 | 0.069013994 | 0.069013994 | 0 | 108
f-K-fp16-0 | 4780/9602 | 32 | 32 | 0 | 0 | 0 | 0 | 1 | 108
q-K-fp16-0 | 4096/6144 | 32 | 32 | 0 | 0 | 0 | 0 | 1 | 90
q-K0-int8-0 | 4096/6144 | 0 | 1 | 0.19182998 | 0.19182998 | 0.19182998 | 0.19182998 | 0 | 46.40625
q-K0-kvarn6-0 | 4096/6144 | 0 | 1 | 0.17990359 | 0.17990359 | 0.17990359 | 0.17990359 | 0 | 90
q-K0-q4_0-0 | 4096/6144 | 0 | 1 | 0.30376262 | 0.30376262 | 0.30376262 | 0.30376262 | 0 | 25.3125
q-K0-kvarn4-0 | 4096/6144 | 31 | 7 | 0.11740503 | 0.062026162 | 0.12031352 | 0.12156001 | 0.85714286 | 90
q-K0-auto-0 | 4096/6144 | 32 | 32 | 0 | 0 | 0 | 0 | 1 | 90
q-K1-auto-0 | 4096/6144 | 32 | 32 | 0 | 0 | 0 | 0 | 1 | 90
q-K1-kvarn4-0 | 4096/6144 | 31 | 7 | 0.11740503 | 0.062026162 | 0.12031352 | 0.12156001 | 0.85714286 | 90
q-K1-q4_0-0 | 4096/6144 | 0 | 1 | 0.30376262 | 0.30376262 | 0.30376262 | 0.30376262 | 0 | 25.3125
q-K1-kvarn6-0 | 4096/6144 | 0 | 1 | 0.17990359 | 0.17990359 | 0.17990359 | 0.17990359 | 0 | 90
q-K1-int8-0 | 4096/6144 | 0 | 1 | 0.19182998 | 0.19182998 | 0.19182998 | 0.19182998 | 0 | 46.40625

The Qwen target KV buffer line uses legacy per-cell flags in engine/src/program/generate.cpp (around line 10838). It does not establish actual KVarN tile or ring residency. Do not infer peak KV or savings from that column.

### Throughput

Forward order followed by reverse order gives an ABBA subsequence for each pair. Raw prefill and decode rates are tok/s. Cells show first / second / mean and sample variance (s2, squared tok/s). Two observations do not establish significance. Glimmer single observations use prompt count divided by pp_s and reported tok_s. Qwen reports 383 timed prompt tokens on a 384-token input. K0 and K1 include gate-row export and 32 generated tokens. These rates include diagnostic overhead.


First|Second|Prefill|Decode|KV MiB reported
---|---|---|---|---
q-K0-int8-0 | q-K1-int8-0 | 320.56 / 349.04 / 334.800 (s2=405.6) | 47.41 / 45.32 / 46.365 (s2=2.184) | 46.40625
q-K0-kvarn6-0 | q-K1-kvarn6-0 | 321.27 / 292.07 / 306.670 (s2=426.3) | 51.57 / 40.92 / 46.245 (s2=56.71) | 90
q-K0-q4_0-0 | q-K1-q4_0-0 | 330.21 / 326.49 / 328.350 (s2=6.919) | 48.12 / 47.43 / 47.775 (s2=0.238) | 25.3125
q-K0-kvarn4-0 | q-K1-kvarn4-0 | 306.55 / 296.74 / 301.645 (s2=48.12) | 38.35 / 41.20 / 39.775 (s2=4.061) | 90
q-K0-auto-0 | q-K1-auto-0 | 332.07 / 327.87 / 329.970 (s2=8.82) | 56.64 / 49.45 / 53.045 (s2=25.85) | 90
n-B0-q4_0-0 | n-B1-q4_0-0 | 351.65 / 347.93 / 349.790 (s2=6.919) | 50.45 / 52.85 / 51.650 (s2=2.88) | 19.125
n-B0-kvarn4-0 | n-B1-kvarn4-0 | 340.28 / 357.74 / 349.010 (s2=152.4) | 52.01 / 54.54 / 53.275 (s2=3.2) | 30.031


Single observation only|Prefill|Decode
---|---|---
f-S3-kvarn4-128 | 59.82 | 2.28
f-K-fp16-0 | 132.55 | 2.97
q-S3-kvarn4-128 | 311.52 | 37.49
q-K-fp16-0 | 351.84 | 42.36
q-R4096-kvarn4-128 | 585.84 | 22.07
g-R4096-kvarn4-128 | 180.39046432047493 | 13.35
g-P112s0-kvarn4-128 | 406.2386652158143 | 33.56
g-P112s1-kvarn4-128 | 405.3564965617083 | 10.24
g-P112s0-kvarn6-128 | 267.5585284280936 | 33.57
g-P112s1-kvarn6-128 | 402.01005025125625 | 10.25
g-P112s0-kvarn_k6v4-128 | 407.42088032011645 | 33.57
g-P112s1-kvarn_k6v4-128 | 403.45821325648416 | 10.26
g-P112s0-q4-128 | 406.2386652158143 | 33.37
g-P112s1-q4-128 | 405.94418267488226 | 11.12
g-P240s0-kvarn4-128 | 624.187256176853 | 29.45
g-P240s1-kvarn4-128 | 613.8107416879795 | 10.67

### Qwen4 snapshot round-trip

The first serve attempt (q-snap1) warned that --prompt-cache 0 disables conversation caching. It is excluded. With --prompt-cache 2 and KVarN4 PT128, q-snap2 continued live and q-snap3 inserted an unrelated request to force parking. The runner consumed GEN 1 requests serially via stdin, waiting for DONE, then QUIT. Prefixes are q640.txt slices [0:256] and [300:573]. Append ID 42 for the next logit comparison. The intervening slices are [560:620] and [561:620]. Compare STRATA_DUMP_FIRST_LOGITS files in full.


```text
strata serve: conversation cache: restored 256 tokens (live) in 8.8 ms; parked=1 bytes=73790616
strata serve: conversation cache: restored 273 tokens (live) in 9.0 ms; parked=3 bytes=211482012
```


E|Live|Restored|Equal bytes|SHA-256 of both files
---|---|---|---|---
256 | q-snap2.1 | q-snap3.2 | 993280 | 1844bc49fc2b057393e933e2b48e1617eccec86331b43987c0fa8e5a7fb72535
273 | q-snap2.3 | q-snap3.5 | 993280 | d9d69a2b1f23ca808484f88467ab1d7d6e498414e2a814f79fbd2c5c068f4ed7

The Qwen4 no-sidecar P240 run accepted 3 suffix drafts. C240 explicitly disabled lookup and suffix drafts (0 of 0). Its 32 IDs matched P240s1 (MTP plus suffix) at all 32 positions.

### Nano quality and MTP

One full-vocabulary FP32 last_logits.bin per arm, same 240-token input. PT128 at 240 has not yet sealed the first compressed tile. This compares the open group only. Decoding 32 tokens crosses the seal at 256. The 15 GiB per-device cap is fixed. With the MTP sidecar the topology changes from 9625/14336 cached experts to 9631/14848.


Reference|Candidate|Rows|Mean = p95 = max KL|Top-1|BF16 MiB|Candidate MiB|Saved MiB
---|---|---|---|---|---|---|---
n-K-bf16-0 | n-K-kvarn4-128 | 1 | 0.0051234275 | 1.0 | 45.0 | 30.758 | 14.242

All three 32-token outputs rendered identical bytes (SHA-256 7d50bae587900524318183ff5c14a2360019dd43cb177b8bd55cc409700624bd, excluding the line break). The CLI prints decoded text. Token-ID parity is unverified. The MTP log reports "accepted=16/34 (47.1%, 2.07 tok/step)".


```text
[nc] KV=bf16 index=bf16 kv_bytes=47185920 draft_kv_bytes=0 mapped=45.000 MiB capacity=45.000 MiB
[nc] pp: 240 tok in 1.204s (199.30 tok/s) | tg: 32 tok in 0.565s (54.89 tok/s) | VRAM expert hits: 67.7% (5879/8680, promos=0)
```


```text
[nc] KV=kvarn index=bf16 kv_bytes=32251904 draft_kv_bytes=0 mapped=30.758 MiB capacity=30.758 MiB
[nc] pp: 240 tok in 1.090s (220.18 tok/s) | tg: 32 tok in 0.557s (55.66 tok/s) | VRAM expert hits: 67.8% (5884/8680, promos=0)
```


```text
[nc] KV=kvarn index=bf16 kv_bytes=32251904 draft_kv_bytes=5898240 mapped=36.383 MiB capacity=36.383 MiB
[nc] pp: 240 tok in 1.022s (234.89 tok/s) | tg: 32 tok in 0.502s (61.72 tok/s) | VRAM expert hits: 64.4% (9091/14120, promos=0)
[nc] MTP: accepted=16/34 (47.1%, 2.07 tok/step)
```

### Paired speed differences

Candidate minus comparison rate, with the ratio of the two means. Nano uses --bench synthetic input, 384 prefill and 32 decode, one repeat per invocation. Nano KV is fixed mapped memory. Qwen auto selected FP16. All arms use the current binaries.


Family|Candidate|Comparison|Prefill delta (ratio)|Decode delta (ratio)
---|---|---|---|---
q | kvarn4 | q4_0 | -26.71 (91.87%) | -8.00 (83.25%)
q | kvarn6 | int8 | -28.13 (91.60%) | -0.12 (99.74%)
n | kvarn4 | q4_0 | -0.78 (99.78%) | +1.62 (103.15%)

### Additional checks

Direct upstream spill comparisons returned 1 for all four build groups. The checker calls ninja -t commands ampere-products. There is no Ninja graph for these Visual Studio builds. The last generated spills.md reports WinError 2 and 286 and 429 untracked Nano device entries. Zero processed objects cannot establish a spill pass. No CMake SpillGate target rebuild was performed.


```text
q FAIL: 0 CUDA objects, 0 entries, 0 spills, 0 blocked, 2 errors (upstream-delta), 0 upstream byte changes (0 increases)
```


```text
f FAIL: 0 CUDA objects, 0 entries, 0 spills, 0 blocked, 2 errors (upstream-delta), 0 upstream byte changes (0 increases)
```


```text
g FAIL: 0 CUDA objects, 0 entries, 0 spills, 0 blocked, 2 errors (upstream-delta), 0 upstream byte changes (0 increases)
```


```text
n FAIL: 0 CUDA objects, 0 entries, 0 spills, 0 blocked, 3 errors (upstream-delta), 0 upstream byte changes (0 increases)
```

The full tools/check run hit the outer 1800 s timeout during snapshot. py-tools had 2891 passed, 32 failed and 130 skipped in 485.08 s. While the server suite was still running, its scratch log printed a fatal Windows access violation. The test process was stopped after that diagnostic and the outer check continued. No cause assigned. The excerpt is preserved in serve-crash.txt.

```text
........................Windows fatal exception: access violation
  File "C:\Users\anbee\projects\Tundra\terminal\serve\test_connection_deadline.py", line 101 in test_a_slow_but_reading_client_is_served
```


```text
cmake-cpu not run
    cmake-metal not run
    cuda-compile not run
    hip-compile not run
    py-tests failed
    py-serve failed
    py-tools failed
    py-optional not run
    host-typecheck not run
    host-test not run
    host-build not run
```

SHA-256 of exact local repository gate logs, including all CTest diagnostics.

```text
8c38107f08d734124eade5bc20cf365b82c61076dab9e05b47c96d85a1003e36 gate0.log
0eb9c88cd44b1c9df72b80dc9bc92ed484dcc125c67a37a9d28791fabd842e0f gate1.log
c0e2382c3ab94fc07f3337ff7d00329e238382bda14bb076139faea0c04b1335 gate2.log
fccd4166a6177700f6582351cad889fe0a12a294209c71f4ac87705abc6c0963 gate3.log
5891119cef87b27ccc597614503dcd94c2757dc6ebc303912ab27435b81c6a4e gate4.log
b7795837bcf20173f88c7ee687c44050ed78d519de247825fbe6a65565d7bc6e gate5.log
46812c01203c8f0864b38a7e950eb504252cfd6aaf5e03cbfef4939c6bcf09af gate6.log
db892ca5b7d9cfb30e2ec9bf993168f094f55c3ebc8950eb2eb5325cff4d0cc5 gate7.log
9b6bde57878b1693446a613a60dabad509ebe0528d156d9a70676ec09ace0db7 gate8.log
21eb9f353c0b08efb73ec5a28f97f8e323d327405025d763b0517a3c9720a564 gate9.log
b330f2760e6b24c5de4d5e30869a62568f3a219a15d28d4e781f0686228999ef gate10.log
2e2d107d2f80634a9641b53113718030d89f4339643d687cd05db09fac510155 gate11.log
98d2ab1200a332902f4a9c7a3aded722667fd47a21d491fc8bf0b74dabf70e56 gate12.log
be413e9953f17c3b0407ce78a91be63b445a4d0828dae3f7e307c9f687c17242 gate13.log
106e7f0e053df181bfdab181870e5e5607651fd433fd041cb695ad613b06d558 gate14.log
4f337827cec88e4eb2969599ceab2d6eb74184db55b27700ec67797aad075e31 whole.log
```

The snapshot pytest process was stopped at 901 seconds, after its configured 900 s allowance. tools/check --only docs,app-gate returned 1. Docs had 3 passed and 4 failed (links, release manifest, capability table, settings register). App gate had 6 passed and 1 failed (install-tests reported No module named pytest in its subprocess). See remaining.log.

### Scope limits

Coverage was bounded by a roughly 25-minute serial model window. Loading and expert placement dominated wall time (104.4 s for the first successful Flash-Next invocation including generation). No 16384-token retrieval or independent peak VRAM sampling. Exact commands and the available fixed allocations are recorded. No Glimmer or Flash-Next ABBA, no Glimmer PT2048 draft parity, no Flash-Next speculator or additional Flash-Next quality arms, no Qwen4 DFlash sidecar test, no further Qwen PT128 or mixed-format ladder. No Nano BF16/q8_0/KVarN6 ABBA, full MTP ladder, or compressed-region tap. No snapshot logits outside Qwen4. Single runs are not performance comparisons. The full matrix and default-path regression gate remain open.

No Linux glimmer-sm86 build or run, no Nano sm86 Safetensors inference, no Linux ampere-pair CI SpillGate, no HIP, SYCL or Metal validation, no Golden-36 certification, no baseline regression conclusion. No changes to defaults or spill baselines.

### Command ledger

Run from the repository root. Environment overrides are JSON, followed by the Windows command line. Each entry gives the run ID, exit status and elapsed seconds. For a repeated CSV argument, the placeholder expands to the entire one-line contents of the named fixture. Local runs.jsonl contains the unabridged lines. Model and binary digests use hashlib.file_digest with sha256. Inspection commands included git status --short --branch, git log -6 --format="%H %s", nvidia-smi and nvcc --version.


```text
qhelp rc=0 0.08s {} build-win-q4/Release/tundra.exe --help
fhelp rc=0 0.08s {} build-win-flash/Release/tundra.exe --help
ghelp rc=0 0.08s {} build-win-glimmer/Release/tundra-glimmer.exe --help
nhelp rc=0 0.08s {} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --help
gate0 rc=0 5.61s {} python tools/check_no_ggml.py --sources
gate1 rc=0 127.54s {} python tools/check_no_mmq.py build-win-q4/Release/tundra.exe
gate2 rc=0 119.13s {} python tools/check_no_mmq.py build-win-flash/Release/tundra.exe
gate3 rc=0 26.51s {} python tools/check_no_mmq.py build-win-glimmer/Release/tundra-glimmer.exe
gate4 rc=0 2.18s {} python tools/check_no_mmq.py build-win-nano/nemochonk/Release/tundra-nemochonk.exe
gate5 rc=0 3.86s {} python tools/check_no_mmq.py build-win-nano/nemochonk/Release/tundra-nemochonk-sm86.exe
gate6 rc=0 1.04s {} python downstream/sync/modular_check.py
gate7 rc=0 0.07s {} python downstream/ci/validate.py
gate8 rc=1 11.18s {} python downstream/gate/check_licenses.py
gate9 rc=8 143.28s {} ctest --test-dir build-win-q4 -C Release --output-on-failure
gate10 rc=8 126.93s {} ctest --test-dir build-win-flash -C Release --output-on-failure
gate11 rc=8 1.63s {} ctest --test-dir build-win-glimmer -C Release --output-on-failure
gate12 rc=8 8.21s {} ctest --test-dir build-win-nano -C Release --output-on-failure
gate13 rc=1 25.01s {} python -m pytest tools/ampere_gate downstream
gate14 rc=1 5.52s {} python -m pytest terminal/tests/test_kv_type_contract.py terminal/tests/test_modular_cli.py terminal/serve/test_modular_env.py terminal/serve/test_prometheus.py
packq rc=0 14.77s {} python terminal/tools/qwen4_direct.py --gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out build-win-q4\c6\q
packf rc=1 0.56s {} python terminal/tools/iq_pack.py --gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --out build-win-q4\c6\f\pack
packf2 rc=0 27.22s {} python terminal/tools/iq_pack.py --gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --out build-win-q4\c6\f\pack --compat-bf16
g-S-kvarn4-2048 rc=0 40.55s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --ids build-win-q4\c6\g2304.txt --max-tokens 8 --kv-type kvarn4 --kv-tail 2048
q-S-kvarn4-128 rc=2 0.12s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-S-kvarn4-128.bin"} build-win-q4/Release/tundra.exe generate --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 8 --greedy --kv-type kvarn4 --kv-tail 128
f-S-kvarn4-128 rc=2 0.11s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\f-S-kvarn4-128.bin"} build-win-flash/Release/tundra.exe generate --pack build-win-q4\c6\f\pack --native C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --ple-gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\f384.txt --max-context 4608 --max-new 8 --greedy --kv-type kvarn4 --kv-tail 128
n-S-kvarn4-128 rc=0 58.03s {"OMP_NUM_THREADS": "32"} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --model C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --split 21 --cpu-threads 32 --overlap 1 --promote 0 --elastic 0 --expert-profile off --vram-experts-gb 15 --ctx 4608 --temp 0 --mtp 0 --ids <n112.txt>,58855,2368,36615,1111,13685,1049,161942,1097,79797,18546,15309,4172,6836,15309,85802,9918,58855,1318,18407,36615,1111,13685,1049,161942,1097,6753,12372,4768,1032,1048,1419,34590,5396,18851,161942,1097,1263,1263,5730,77922,76744,15309,4172,6836,15309,85802,9918,58855,36422,36615,1111,13685,1049,161942,1097,5396,68407,36422,1263,1263,5730,6836,58855,2368,134187,36615,1111,13685,1049,15309,4172,6836,15309,85802,9918,80954,118260,58078,1052,67543,20808,58855,2354,90715,7829,20808,5298,43378,1102,5396,118260,161942,1097,1517,26567,24082,185499,1263,1263,5730,6836,14160,1926,16335,25911,2368,174722,25730,15309,4172,6836,15309,85802,9918,80954,41767,1775,1263,41123,63008,22496,1372,20808,14160,1926,16335,25911,20808,5298,1032,1860,5396,19670,161942,1097,1517,41767,4101,1263,65675,1263,1276,1276,11571,10223,2686,1308,12938,1308,1263,5730,47604,5052,44875,17443,1104,20140,14174,1263,1263,5730,47604,5052,44875,2659,1097,14174,1263,1263,5730,47604,5052,44875,5395,14174,14966,1263,1263,5730,47604,5052,44875,12487,14174,5852,79857,1263,1263,5730,47604,5052,44875,36811,14174,17284,2768,1263,1263,5730,47604,5052,44875,77705,18949,14174,160376,1117,1269,1263,1263,5730,47604,5052,44875,29167,14174,135748,1263,2686,1276,13542,1044,2938,7605,1044,1413,89671,1376,5198,1046,11624,161942,1097,1517,2615,52417,1717,1724,2615,34784,38322,12017,1046,3643,7052,12780,1046,59738,2831,17887,28390,1065,48961,46594,3682,2668,3351,39180,9866,1104,1413,3370,38156,1044,4313,1263,37583,3871,62935,1046,9618,21029 --gen 8 --kv-type kvarn4 --kv-tail 128
g-K-fp16-0 rc=0 28.71s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-fp16-0 --jobs-full-logits --kv-type fp16 --kv-tail 0
g-K-q8-0 rc=0 14.21s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-q8-0 --jobs-full-logits --kv-type q8 --kv-tail 0
g-K-fp8-0 rc=0 14.21s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-fp8-0 --jobs-full-logits --kv-type fp8 --kv-tail 0
g-K-q4-0 rc=0 14.36s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-q4-0 --jobs-full-logits --kv-type q4 --kv-tail 0
g-K-kvarn6-0 rc=0 15.1s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn6-0 --jobs-full-logits --kv-type kvarn6 --kv-tail 0
g-K-kvarn4-0 rc=0 14.92s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn4-0 --jobs-full-logits --kv-type kvarn4 --kv-tail 0
g-K-kvarn5-0 rc=0 15.03s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn5-0 --jobs-full-logits --kv-type kvarn5 --kv-tail 0
g-K-kvarn_k6v4-0 rc=0 14.99s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn_k6v4-0 --jobs-full-logits --kv-type kvarn_k6v4 --kv-tail 0
g-K-q8-128 rc=0 15.45s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-q8-128 --jobs-full-logits --kv-type q8 --kv-tail 128
g-K-fp8-128 rc=0 15.21s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-fp8-128 --jobs-full-logits --kv-type fp8 --kv-tail 128
g-K-q4-128 rc=0 15.22s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-q4-128 --jobs-full-logits --kv-type q4 --kv-tail 128
g-K-kvarn6-128 rc=0 14.92s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn6-128 --jobs-full-logits --kv-type kvarn6 --kv-tail 128
g-K-kvarn4-128 rc=0 14.99s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn4-128 --jobs-full-logits --kv-type kvarn4 --kv-tail 128
g-K-kvarn5-128 rc=0 14.97s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn5-128 --jobs-full-logits --kv-type kvarn5 --kv-tail 128
g-K-kvarn_k6v4-128 rc=0 15.06s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn_k6v4-128 --jobs-full-logits --kv-type kvarn_k6v4 --kv-tail 128
g-K-kvarn4-2048 rc=0 15.37s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs640.jsonl --jobs-out build-win-q4\c6\g-K-kvarn4-2048 --jobs-full-logits --kv-type kvarn4 --kv-tail 2048
g-KL-fp16-0 rc=0 15.83s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs2304.jsonl --jobs-out build-win-q4\c6\g-KL-fp16-0 --jobs-full-logits --kv-type fp16 --kv-tail 0
g-KL-kvarn4-2048 rc=0 23.96s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --jobs build-win-q4\c6\jobs2304.jsonl --jobs-out build-win-q4\c6\g-KL-kvarn4-2048 --jobs-full-logits --kv-type kvarn4 --kv-tail 2048
g-P112s0-kvarn4-128 rc=0 14.47s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --ids build-win-q4\c6\g112.txt --max-tokens 32 --kv-type kvarn4 --kv-tail 128
g-P112s1-kvarn4-128 rc=0 19.2s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --draft E:\models\Muse-Glimmer-1.5-30B-GGUF\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --ids build-win-q4\c6\g112.txt --max-tokens 32 --kv-type kvarn4 --kv-tail 128
g-P112s0-kvarn6-128 rc=0 14.69s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --ids build-win-q4\c6\g112.txt --max-tokens 32 --kv-type kvarn6 --kv-tail 128
g-P112s1-kvarn6-128 rc=0 18.48s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --draft E:\models\Muse-Glimmer-1.5-30B-GGUF\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --ids build-win-q4\c6\g112.txt --max-tokens 32 --kv-type kvarn6 --kv-tail 128
g-P112s0-kvarn_k6v4-128 rc=0 14.41s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --ids build-win-q4\c6\g112.txt --max-tokens 32 --kv-type kvarn_k6v4 --kv-tail 128
g-P112s1-kvarn_k6v4-128 rc=0 18.01s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --draft E:\models\Muse-Glimmer-1.5-30B-GGUF\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --ids build-win-q4\c6\g112.txt --max-tokens 32 --kv-type kvarn_k6v4 --kv-tail 128
g-P112s0-q4-128 rc=0 14.38s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --ids build-win-q4\c6\g112.txt --max-tokens 32 --kv-type q4 --kv-tail 128
g-P112s1-q4-128 rc=0 17.77s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --draft E:\models\Muse-Glimmer-1.5-30B-GGUF\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --ids build-win-q4\c6\g112.txt --max-tokens 32 --kv-type q4 --kv-tail 128
g-P240s0-kvarn4-128 rc=0 14.427s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --ids build-win-q4\c6\g240.txt --max-tokens 32 --kv-type kvarn4 --kv-tail 128
g-P240s1-kvarn4-128 rc=0 18.32s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --draft E:\models\Muse-Glimmer-1.5-30B-GGUF\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --ids build-win-q4\c6\g240.txt --max-tokens 32 --kv-type kvarn4 --kv-tail 128
g-R4096-kvarn4-128 rc=0 36.08s {"OMP_NUM_THREADS": "32"} build-win-glimmer/Release/tundra-glimmer.exe --model E:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf --gpus 1 --ctx 4608 --elastic 0 --temp 0 --suffix 0 --ids build-win-q4\c6\g4096.txt --max-tokens 4 --kv-type kvarn4 --kv-tail 128
q-S2-kvarn4-128 rc=2 1.26s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-S2-kvarn4-128.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --kv-type kvarn4 --kv-tail 128
f-S2-kvarn4-128 rc=2 1.12s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\f-S2-kvarn4-128.bin"} build-win-flash/Release/tundra.exe --pack build-win-q4\c6\f\pack --native C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --ple-gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\f384.txt --max-context 4608 --max-new 32 --greedy --kv-type kvarn4 --kv-tail 128
q-S3-kvarn4-128 rc=0 43.75s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-S3-kvarn4-128.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 128
f-S3-kvarn4-128 rc=0 104.4s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\f-S3-kvarn4-128.bin"} build-win-flash/Release/tundra.exe --pack build-win-q4\c6\f\pack --native C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --ple-gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\f384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 128
f-K-fp16-0 rc=0 41.78s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\f-K-fp16-0.bin"} build-win-flash/Release/tundra.exe --pack build-win-q4\c6\f\pack --native C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --ple-gguf C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\f384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type fp16 --kv-tail 0
q-K-fp16-0 rc=0 31.74s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K-fp16-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type fp16 --kv-tail 0
q-snap1 rc=0 23.68s {"OMP_NUM_THREADS": "32", "STRATA_DUMP_FIRST_LOGITS": "build-win-q4\\c6\\q-snap1"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --max-context 4608 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 128 --serve --conversation-cache-mib 1024 --conversation-cache-min-tokens 1 --conversation-cache-park-gain 0 --prompt-cache 0 stdin=q-snap1.in
q-R4096-kvarn4-128 rc=0 21.08s {"OMP_NUM_THREADS": "32"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q4096.txt --max-context 4608 --max-new 4 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 128
q-P240s0-kvarn4-128 rc=0 16.05s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-P240s0-kvarn4-128.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q240.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 128
q-P240s1-kvarn4-128 rc=0 16.52s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-P240s1-kvarn4-128.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q240.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --mtp build-win-q4\c6\q\mtp --spec 3 --kv-type kvarn4 --kv-tail 128
q-K0-int8-0 rc=0 15.74s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K0-int8-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type int8 --kv-tail 0
q-K0-kvarn6-0 rc=0 16.26s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K0-kvarn6-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn6 --kv-tail 0
q-K0-q4_0-0 rc=0 15.69s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K0-q4_0-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type q4_0 --kv-tail 0
q-K0-kvarn4-0 rc=0 15.94s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K0-kvarn4-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 0
q-K0-auto-0 rc=0 16.01s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K0-auto-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type auto --kv-tail 0
q-K1-auto-0 rc=0 16.25s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K1-auto-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type auto --kv-tail 0
q-K1-kvarn4-0 rc=0 15.84s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K1-kvarn4-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 0
q-K1-q4_0-0 rc=0 16.17s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K1-q4_0-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type q4_0 --kv-tail 0
q-K1-kvarn6-0 rc=0 16.45s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K1-kvarn6-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn6 --kv-tail 0
q-K1-int8-0 rc=0 15.65s {"OMP_NUM_THREADS": "32", "STRATA_GATE_ROWS": "build-win-q4\\c6\\q-K1-int8-0.bin"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q384.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type int8 --kv-tail 0
q-C240-kvarn4-128 rc=0 15.68s {"OMP_NUM_THREADS": "32"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --tokens-file build-win-q4\c6\q240.txt --max-context 4608 --max-new 32 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 128 --suffix-draft 0 --lookup-max-t 0
q-snap2 rc=0 16.5s {"OMP_NUM_THREADS": "32", "STRATA_DUMP_FIRST_LOGITS": "build-win-q4\\c6\\q-snap2"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --max-context 4608 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 128 --suffix-draft 0 --lookup-max-t 0 --serve --conversation-cache-mib 1024 --conversation-cache-min-tokens 1 --conversation-cache-park-gain 0 --prompt-cache 2 stdin=q-snap2.in
q-snap3 rc=0 17.97s {"OMP_NUM_THREADS": "32", "STRATA_DUMP_FIRST_LOGITS": "build-win-q4\\c6\\q-snap3"} build-win-q4/Release/tundra.exe --pack build-win-q4\c6\q\pack --native E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple-gguf E:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0,1 --expert-cache 4096 --expert-cache-device1 auto --adapt-swaps 0 --mmap-experts --ple-io direct --pool-workers 32 --no-host-worker --max-context 4608 --greedy --prefill 512 --spec 2 --pcie-frac 0 --kv-type kvarn4 --kv-tail 128 --suffix-draft 0 --lookup-max-t 0 --serve --conversation-cache-mib 1024 --conversation-cache-min-tokens 1 --conversation-cache-park-gain 0 --prompt-cache 2 stdin=q-snap3.in
n-K-bf16-0 rc=0 67.41s {"OMP_NUM_THREADS": "32"} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --model C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --split 21 --cpu-threads 32 --overlap 1 --promote 0 --elastic 0 --expert-profile off --vram-experts-gb 15 --ctx 4608 --temp 0 --mtp 0 --ids <n112.txt>,58855,2368,36615,1111,13685,1049,161942,1097,79797,18546,15309,4172,6836,15309,85802,9918,58855,1318,18407,36615,1111,13685,1049,161942,1097,6753,12372,4768,1032,1048,1419,34590,5396,18851,161942,1097,1263,1263,5730,77922,76744,15309,4172,6836,15309,85802,9918,58855,36422,36615,1111,13685,1049,161942,1097,5396,68407,36422,1263,1263,5730,6836,58855,2368,134187,36615,1111,13685,1049,15309,4172,6836,15309,85802,9918,80954,118260,58078,1052,67543,20808,58855,2354,90715,7829,20808,5298,43378,1102,5396,118260,161942,1097,1517,26567,24082,185499,1263,1263,5730,6836,14160,1926,16335,25911,2368,174722,25730,15309,4172,6836,15309,85802,9918,80954,41767,1775,1263,41123,63008,22496,1372,20808,14160,1926,16335,25911,20808 --gen 32 --dump-taps build-win-q4\c6\n-K-bf16-0 --kv-type bf16 --kv-tail 0
n-K-kvarn4-128 rc=0 50.4s {"OMP_NUM_THREADS": "32"} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --model C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --split 21 --cpu-threads 32 --overlap 1 --promote 0 --elastic 0 --expert-profile off --vram-experts-gb 15 --ctx 4608 --temp 0 --mtp 0 --ids <n112.txt>,58855,2368,36615,1111,13685,1049,161942,1097,79797,18546,15309,4172,6836,15309,85802,9918,58855,1318,18407,36615,1111,13685,1049,161942,1097,6753,12372,4768,1032,1048,1419,34590,5396,18851,161942,1097,1263,1263,5730,77922,76744,15309,4172,6836,15309,85802,9918,58855,36422,36615,1111,13685,1049,161942,1097,5396,68407,36422,1263,1263,5730,6836,58855,2368,134187,36615,1111,13685,1049,15309,4172,6836,15309,85802,9918,80954,118260,58078,1052,67543,20808,58855,2354,90715,7829,20808,5298,43378,1102,5396,118260,161942,1097,1517,26567,24082,185499,1263,1263,5730,6836,14160,1926,16335,25911,2368,174722,25730,15309,4172,6836,15309,85802,9918,80954,41767,1775,1263,41123,63008,22496,1372,20808,14160,1926,16335,25911,20808 --gen 32 --dump-taps build-win-q4\c6\n-K-kvarn4-128 --kv-type kvarn4 --kv-tail 128
n-P240s1-kvarn4-128 rc=0 52.27s {"OMP_NUM_THREADS": "32"} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --model C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --split 21 --cpu-threads 32 --overlap 1 --promote 0 --elastic 0 --expert-profile off --vram-experts-gb 15 --ctx 4608 --temp 0 --mtp 1 --mtp-gguf C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --ids <n112.txt>,58855,2368,36615,1111,13685,1049,161942,1097,79797,18546,15309,4172,6836,15309,85802,9918,58855,1318,18407,36615,1111,13685,1049,161942,1097,6753,12372,4768,1032,1048,1419,34590,5396,18851,161942,1097,1263,1263,5730,77922,76744,15309,4172,6836,15309,85802,9918,58855,36422,36615,1111,13685,1049,161942,1097,5396,68407,36422,1263,1263,5730,6836,58855,2368,134187,36615,1111,13685,1049,15309,4172,6836,15309,85802,9918,80954,118260,58078,1052,67543,20808,58855,2354,90715,7829,20808,5298,43378,1102,5396,118260,161942,1097,1517,26567,24082,185499,1263,1263,5730,6836,14160,1926,16335,25911,2368,174722,25730,15309,4172,6836,15309,85802,9918,80954,41767,1775,1263,41123,63008,22496,1372,20808,14160,1926,16335,25911,20808 --gen 32 --kv-type kvarn4 --kv-tail 128
n-B0-q4_0-0 rc=0 53.74s {"OMP_NUM_THREADS": "32"} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --model C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --split 21 --cpu-threads 32 --overlap 1 --promote 0 --elastic 0 --expert-profile off --vram-experts-gb 15 --ctx 4608 --temp 0 --mtp 0 --bench --pp 384 --tg 32 --repeats 1 --kv-type q4_0 --kv-tail 0
n-B0-kvarn4-0 rc=0 49.92s {"OMP_NUM_THREADS": "32"} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --model C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --split 21 --cpu-threads 32 --overlap 1 --promote 0 --elastic 0 --expert-profile off --vram-experts-gb 15 --ctx 4608 --temp 0 --mtp 0 --bench --pp 384 --tg 32 --repeats 1 --kv-type kvarn4 --kv-tail 0
n-B1-kvarn4-0 rc=0 50.15s {"OMP_NUM_THREADS": "32"} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --model C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --split 21 --cpu-threads 32 --overlap 1 --promote 0 --elastic 0 --expert-profile off --vram-experts-gb 15 --ctx 4608 --temp 0 --mtp 0 --bench --pp 384 --tg 32 --repeats 1 --kv-type kvarn4 --kv-tail 0
n-B1-q4_0-0 rc=0 49.76s {"OMP_NUM_THREADS": "32"} build-win-nano/nemochonk/Release/tundra-nemochonk.exe --model C:\models\NemoChonk-Nano-95B-A7B-Preview-GGUF\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --split 21 --cpu-threads 32 --overlap 1 --promote 0 --elastic 0 --expert-profile off --vram-experts-gb 15 --ctx 4608 --temp 0 --mtp 0 --bench --pp 384 --tg 32 --repeats 1 --kv-type q4_0 --kv-tail 0
spillq rc=1 0.87s {} python tools/ampere_gate/check_ptxas_spills.py --cuobjdump "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\cuobjdump.EXE" --arch 86-real --geometry q4_lite --compare-upstream build-win-q4/Release/tundra.exe
spillf rc=1 0.86s {} python tools/ampere_gate/check_ptxas_spills.py --cuobjdump "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\cuobjdump.EXE" --arch 86-real --geometry flash_next --compare-upstream build-win-flash/Release/tundra.exe
spillg rc=1 0.43s {} python tools/ampere_gate/check_ptxas_spills.py --cuobjdump "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\cuobjdump.EXE" --arch 86-real --geometry q4_lite --compare-upstream build-win-glimmer/Release/tundra-glimmer.exe
spilln rc=1 0.17s {} python tools/ampere_gate/check_ptxas_spills.py --cuobjdump "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\cuobjdump.EXE" --arch 86-real --geometry flash_next --compare-upstream build-win-nano/nemochonk/Release/tundra-nemochonk.exe build-win-nano/nemochonk/Release/tundra-nemochonk-sm86.exe
whole rc=timeout 1800.01s {} python tools/check
remaining rc=1 78.5s {} python tools/check --only docs,app-gate
```
