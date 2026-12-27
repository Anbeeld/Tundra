# Inkling 2 Mini GSQ-RCO on a single CUDA device

Use an IQ3_S, IQ3_XXS or IQ2_S target and the matching projector and drafter from
[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF).

```sh
./tundra-inkling \
  --model "$DIR/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf" \
  --vision "$DIR/mmproj-Inkling-2-Mini-BF16.gguf" \
  --draft dspark --dspark "$DIR/dspark-Inkling-2-Mini-Q8_0.gguf" \
  --kv fp8 --ctx 131072 --serve
```

The native protocol uses stdin and stdout. Check for `drafting=dspark` and
`images=1` in INFO, then check the offered and accepted counters in DONE.
Pass the DSpark path explicitly. This loader accepts the three-layer layout
with separate context mixes and a vocabulary-sized Markov output matrix.
It scores the candidate shortlist directly. The vision reader validates
all 422 projector tensors and transposes the patch filters for the existing
interleaved RGB input. The original weight files stay unchanged.

## Reproducing comparisons

- Plain decoding uses `--draft off` with no drafter path.
- A single SM80, SM86 or SM89 CUDA card selects the compact GSQ-RCO trunk
  with planar Q8_0 attention, BF16 sink and Q8_ROW controllers and output
  projection. Use `--draft dspark --dspark FILE` for the three-layer sidecar:
  selecting the mode alone does not import the prefolded layout. With
  automatic compaction, `--draft auto --dspark FILE` also selects DSpark.
  An explicit `TUNDRA_INK_DRAFTER` takes priority, including `off`.
  The compact trunk changes dense and output arithmetic relative to BF16.
- `TUNDRA_INK_STOCK_IQ1_M=1` additionally reproduces the v0.2.43 SF4
  conversion of IQ1_M layers for comparisons. Leave it unset to run native
  IQ1_M. A conversion can change generated tokens.
- For supported resident IQ layers, single-token and grouped verification
  use matching two-limb FP16 gate/up and FP16 down reductions at widths
  1 through 8. To compare with G32 use `TUNDRA_INK_VERIFY_IQ=1` and
  `TUNDRA_INK_M1_IQ_TC=0` together. To disable grouped dispatch set
  both switches to 0.
- Prefix lookup lets single-slot DSpark on sm_80, sm_86 and sm_89 propose a
  repeated suffix before running the drafter. It looks back up to 8192 tokens, matches
  3 to 32 IDs, and offers up to 7 tokens. The target still verifies every
  proposal. No match falls through to the existing beam search. Defaults
  for this path are beam 1, cost 18 and plain 1. Explicit spec options
  take priority. Set `TUNDRA_INK_LOOKUP=0` to disable lookup.
- For greedy comparisons keep the same prompt, KV type, compact setting and
  control vector. Check the actual ID stream, not only the decoded string.
  The global FP8 path uses the same per-row attention reduction when the
  allocated cache reaches the tensor-core rule threshold.

The planar window uses two signed base-128 digits per activation with one
scale per 32 channels. `TUNDRA_INK_PLANAR_DIGITS=2` selects integer MMA,
1 (default) uses DP4A, and 0 selects the FP16 tile. `TUNDRA_INK_PLANAR_SCALAR=1`
overrides these for the scalar reference. The modes have different sum
orders. Use the same mode for plain and DSpark, and start a new process
after changing options. `TUNDRA_INK_PLANAR_FLASH=2` applies fused FP8
attention to eligible prefill chunks; 1 excludes the first chunk, 0 leaves
the original planner in charge. For a noncompact baseline set
`TUNDRA_INK_GGUF_COMPACT=0`, `TUNDRA_INK_Q8_0_DENSE=0`,
`TUNDRA_INK_PLANAR_DENSE=0` and `TUNDRA_INK_M1_IQ_TC=0`. Parity
between two greedy runs is not a guarantee of parity with a BF16 run.

## Numerical checks

With a CUDA 12.8 sm_86 build directory in `B`, run the standalone tests
from the repository root on an available card. The CPU reference uses
double accumulation of decoded weights, both with and without rounded inputs.

```sh
c++ -std=c++20 -O2 downstream/inkling/test_lookup.cpp -o "$TMPDIR/lookup_test"
"$TMPDIR/lookup_test"
c++ -std=c++20 -O2 downstream/inkling/test_policy.cpp -o "$TMPDIR/policy_test"
"$TMPDIR/policy_test"
inc="-Iengine/src/inkling2/cuda -Iengine/include -I$B/strata_geometry"
nvcc -O3 -arch=sm_86 -std=c++20 --expt-relaxed-constexpr $inc \
  -DINK_VERIFY_IQ_CPU_REFERENCE engine/src/inkling2/cuda/ink_verify_iq_test.cu \
  "$B/libstrata_quant.a" -lcublas -lgomp -o "$TMPDIR/g32test"
nvcc -O3 -arch=sm_86 -std=c++20 --expt-relaxed-constexpr $inc \
  downstream/inkling/test_tc_verify.cu -lcublas -o "$TMPDIR/tctest"
nvcc -O3 -arch=sm_86 -std=c++20 --expt-relaxed-constexpr $inc \
  downstream/inkling/test_window.cu -lcublas -o "$TMPDIR/windowtest"
nvcc -O3 -arch=sm_86 -std=c++20 --expt-relaxed-constexpr $inc \
  downstream/inkling/test_greedy.cu -lcublas -o "$TMPDIR/greedytest"
"$TMPDIR/g32test"
"$TMPDIR/tctest"
"$TMPDIR/windowtest"
"$TMPDIR/greedytest"
```

## Origin

The single-token CUDA specialization adapts the IQ gate/up and IQ4_NL and
Q2_0 down kernels in `src/ik2/ik2_kernels.cu` lines 7856-7981 of
`alesha-pro/maya-inkling-mini` at `262540e42ddc3523ee8b0e1cb94fa3cd9d879210`.
The DSpark loader follows the prefolded layout in that tree's
`src/ik2/ik2_draft.cu`. See [MIT notices](../../third_party/project-maya/LICENSE)
and [other Inkling adaptations](../../docs/AMPERE_HARVEST_ATTRIBUTION.md).

## Loader test

From the repository root, use the two public GGUF sidecars. This test needs
a C++20 compiler and about 1.7 GiB of free host memory during buffer growth.

```sh
c++ -O2 -std=c++20 -Iengine/include -Iengine/src/inkling2 \
  downstream/inkling/test_sidecars.cpp -o "$TMPDIR/test_sidecars"
"$TMPDIR/test_sidecars" "$DIR/mmproj-Inkling-2-Mini-BF16.gguf" \
  "$DIR/dspark-Inkling-2-Mini-Q8_0.gguf"
```
