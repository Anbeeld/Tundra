# Ampere code origins

## DeepSeek header audit

Niko1221/Strata 5a390ff9c9b4091b4dfa290328e0588fcdf18537 had 26 files matching
`git grep -inE 'Peasant Smith|project-maya|project maya' -- engine/src/dsv41`.
Lines below refer to that revision, including subsequent port notes and references in comments.
Most headers cite mw00/project-maya v1.1.17, Peasant Smith and the Project Maya contributors, MIT.
The packaging notice (tools/packaging/dsv41/NOTICE-dsv41.txt line 3) described a cleanroom runtime.
The referenced third_party/project-maya/NOTICE.md and LICENSE were absent. Both are restored here.
This inventories declarations, not an independent chain-of-title review.

- `engine/src/dsv41/ds4_attn_split.cuh` lines 1, 2
- `engine/src/dsv41/ds4_engram_io.hpp` lines 1, 2
- `engine/src/dsv41/ds4_gguf.cu` lines 1, 2
- `engine/src/dsv41/ds4_gguf.cuh` lines 1, 2
- `engine/src/dsv41/ds4_gguf_cpu.cpp` lines 1, 2
- `engine/src/dsv41/ds4_gguf_cpu.hpp` lines 1, 2
- `engine/src/dsv41/ds4_iq.cu` lines 1, 2
- `engine/src/dsv41/ds4_iq.cuh` lines 1, 2
- `engine/src/dsv41/ds4_kernels.cu` lines 1, 2, 510, 1804
- `engine/src/dsv41/ds4_kernels.cuh` lines 1, 2
- `engine/src/dsv41/ds4_main.cpp` lines 1, 2, 238, 1142, 1551, 1649, 1716, 1993
- `engine/src/dsv41/ds4_model.cu` lines 1, 2, 914, 1017, 1341, 1349, 1570, 2711, 3760, 4224, 4469, 4814, 5546, 7522, 8927, 9626, 9664, 9698, 9853, 11792, 11965, 12485, 13318, 14058, 15472, 15767
- `engine/src/dsv41/ds4_model.hpp` lines 1, 2, 192, 221
- `engine/src/dsv41/ds4_mx_kern.inc` lines 1, 2
- `engine/src/dsv41/ds4_numerics.cuh` lines 1, 2, 21
- `engine/src/dsv41/ds4_os.hpp` lines 1, 2, 50
- `engine/src/dsv41/ds4_pool.hpp` lines 1, 2
- `engine/src/dsv41/ds4_q6k.cuh` lines 1, 2
- `engine/src/dsv41/ds4_ring_link.hpp` lines 3
- `engine/src/dsv41/ds4_vision.cu` lines 1, 2
- `engine/src/dsv41/ds4_vision.cuh` lines 1, 2
- `engine/src/dsv41/vendor/exl3.cu` lines 1, 2
- `engine/src/dsv41/vendor/exl3_cpu.cpp` lines 5, 6
- `engine/src/dsv41/vendor/exl3_legacy.cu` lines 1, 2
- `engine/src/dsv41/vendor/moe_win.cu` lines 1, 2, 4
- `engine/src/dsv41/vendor/sampler.cu` lines 1, 2

## Additional MIT sources

The full notices are in third_party/project-maya/LICENSE. No external quantization codebooks are imported.

- H3. alesha-pro/project-maya b95b59edc4e5cd2bd059834d0a317f4b410e4498, src/ds4/ds4_gguf.cu lines 501-682, 1629-1678, alesha-pro, MIT. CUDA Q8 staging, tensor core math, checks and dispatch adapted to Strata launches.
- H1. alesha-pro/maya-inkling-mini 262540e42ddc3523ee8b0e1cb94fa3cd9d879210, src/ik2/ik2_kernels.cu lines 32-33, 189-203, 1017-1022, 3201-3209, 6030-6033, 6704-6710, 7522-7855, 7888-7895, 7982-8143 and launch choices 9274-9282. MIT, alesha-pro (grouped and IQ changes), Project Maya contributors including OscarSheng and cobra91. Uses Strata routing, SITU and existing grids. STRATA_INK_VERIFY_IQ=1 changes the activation arithmetic for both decode and short windows. No new dense repack.
- H4. alesha-pro/project-maya edd579899a70879c7a67822713b336b40678582e, src/ds4/ds4_model.cu lines 5108-5110, 5963-5971, 17228-17243, alesha-pro, MIT. Adapted to Strata partial registration and scratch allocation. The 747e1d8999b55696519d6f9643a0eb13d89abd85 tree has no serve/test_prompt_memo.py. The edit and literal test scenarios follow mw00/project-maya e64dbd3fa2a9a0be88ae2b0ab68246f59783b925, serve/test_prompt_memo.py, mw00, MIT. No loan allocator imported.
- H6. alesha-pro/project-maya 7aa0a459ead4bd0f6349c64a40073a885ca6f887, src/ling/ling_sys.hpp (alesha-pro, 0b14d20253cebb69f7269a082b301506b7cb192a), src/ling/ling_model.cu (Project Maya contributors), MIT. Design reference for bounded validation, read calibration and buffered fallback. Strata keeps its own in-memory KDA snapshot and asynchronous Linux reader.
