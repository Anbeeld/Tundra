<!-- SPDX-License-Identifier: MIT -->
# KVarN and Precision Tail on Ampere, 2026-12-29

**Partial verification. The release gates are not green.** All four Windows GGUF targets generated tokens. Both 4096-token retrieval checks succeeded. Qwen4 restored byte-identical logits at two boundaries. Glimmer DFlash passed all four 32-token comparisons at position 128. Some KL and speed results missed their thresholds. Full CTest and both pytest selections failed. The model window ran from about 07:02:30 to 07:27:30 local time, including loading. Results below are limited to the named cases.

## Environment and provenance

Host inventory supplied for this run: Windows 11 Pro, Ryzen 9 9950X (16 cores, 32 threads), 93.67 GiB RAM. Local nvidia-smi identified two GeForce RTX 3090 cards (sm_86, 24576 MiB each, WDDM, driver 616.56, 269 W limits). CUDA driver API 13.4, nvcc 13.3.73. Existing Windows Release binaries, no independent proof of the source revision embedded in each artifact. No executable from the base was measured.


```text
7b866b1826bb644bc55d04a3fdccca85c6f08a62 [TUI] Add KVarN and Precision Tail CLI, serve, config, and Prometheus telemetry support
4757d1c14250297cb91e14ab4dcab8a0e7cb0cac [Engine] Add KVarN and Precision Tail support for NemoChonk Nano (portable and sm86)
1ed0c99272f2e28dffbdb941a1b3ebff7956c976 [Engine] Add KVarN and Precision Tail support for Muse-Glimmer (tundra-glimmer and sm86)
0d4b95766e1fce9b673d2dd92221e3f2810a8eba [Engine] Add KVarN and Precision Tail support for tundra (q4_lite and flash_next)
58d5b2068109abc2776344fa707ba6f8de3dd9f6 [Engine] Add shared KVarN codec spec, deterministic encoder, and unit tests
707f71c93308abefd6117e05a21f1f6649328f1d Bump version to 0.2.0
```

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

## Repository checks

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

### Full Release CTest suites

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

### Python suites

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

## Inputs and measurement method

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

## Exact KL and top-1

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

## Hardware smoke and SWA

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

## Boundary parity and retrieval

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

## Qwen gate rows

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

## Throughput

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

## Qwen4 snapshot round-trip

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

## Nano quality and MTP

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

## Paired speed differences

Candidate minus comparison rate, with the ratio of the two means. Nano uses --bench synthetic input, 384 prefill and 32 decode, one repeat per invocation. Nano KV is fixed mapped memory. Qwen auto selected FP16. All arms use the current binaries.


Family|Candidate|Comparison|Prefill delta (ratio)|Decode delta (ratio)
---|---|---|---|---
q | kvarn4 | q4_0 | -26.71 (91.87%) | -8.00 (83.25%)
q | kvarn6 | int8 | -28.13 (91.60%) | -0.12 (99.74%)
n | kvarn4 | q4_0 | -0.78 (99.78%) | +1.62 (103.15%)

## Additional checks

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

## Scope limits

Coverage was bounded by a roughly 25-minute serial model window. Loading and expert placement dominated wall time (104.4 s for the first successful Flash-Next invocation including generation). No 16384-token retrieval or independent peak VRAM sampling. Exact commands and the available fixed allocations are recorded. No Glimmer or Flash-Next ABBA, no Glimmer PT2048 draft parity, no Flash-Next speculator or additional Flash-Next quality arms, no Qwen4 DFlash sidecar test, no further Qwen PT128 or mixed-format ladder. No Nano BF16/q8_0/KVarN6 ABBA, full MTP ladder, or compressed-region tap. No snapshot logits outside Qwen4. Single runs are not performance comparisons. The full matrix and default-path regression gate remain open.

No Linux glimmer-sm86 build or run, no Nano sm86 Safetensors inference, no Linux ampere-pair CI SpillGate, no HIP, SYCL or Metal validation, no Golden-36 certification, no baseline regression conclusion. No changes to defaults or spill baselines.

## Command ledger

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
