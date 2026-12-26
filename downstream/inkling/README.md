# Inkling 2 Mini GSQ-RCO on a single CUDA device

Use a public IQ3_XXS or IQ2_S target and the matching projector and drafter from
[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF).

```sh
SHUNTMOD_INK_DRAFTER=dspark ./shuntmod-inkling \
  --model "$DIR/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf" \
  --vision "$DIR/mmproj-Inkling-2-Mini-BF16.gguf" \
  --draft on --dspark "$DIR/dspark-Inkling-2-Mini-Q8_0.gguf" \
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
- `SHUNTMOD_INK_GGUF_COMPACT=1` selects the compact trunk used by stock for
  these files. It changes dense and output projection arithmetic.
- `SHUNTMOD_INK_STOCK_IQ1_M=1` additionally reproduces the v0.2.43 SF4
  conversion of IQ1_M layers for comparisons. Leave it unset to run native
  IQ1_M. A conversion can change generated tokens.
- `SHUNTMOD_INK_VERIFY_IQ=1` keeps both G32 activation roundings. For
  homogeneous GSQ layers at widths 1 to 8 it uses a split INT8 tensor-core
  down projection for IQ4_NL. Q2_0 and gate/up keep their lane-wise sums.
  FP16 experts are retained as a numerical test reference only.
- `SHUNTMOD_INK_LOOKUP=1` lets single-slot DSpark on sm_86 propose a repeated
  suffix before running the drafter. It looks back up to 8192 tokens, matches
  3 to 32 IDs, and offers up to 7 tokens. The target still verifies every
  proposal. No match falls through to the existing beam search.
- For greedy comparisons keep the same prompt, KV type, compact setting and
  control vector. Check the actual ID stream, not only the decoded string.
  The global FP8 path uses the same per-row attention reduction when the
  allocated cache reaches the tensor-core rule threshold.

Keep `SHUNTMOD_INK_PLANAR_DENSE` and `SHUNTMOD_INK_M1_IQ_TC` off for
exact greedy comparisons. Planar Q8_0 changes dense projection arithmetic.
It also enables single-token FP16 expert tiles unless overridden with
`SHUNTMOD_INK_M1_IQ_TC=0`. Neither setting guarantees token parity with
grouped verification. Prefix lookup and grouped verification are separate
opt-ins.

## Numerical checks

With a CUDA 12.8 sm_86 build directory in `B`, run the standalone tests
from the repository root on an available card. The CPU reference uses
double accumulation of decoded weights, both with and without rounded inputs.

```sh
c++ -std=c++20 -O2 downstream/inkling/test_lookup.cpp -o "$TMPDIR/lookup_test"
"$TMPDIR/lookup_test"
inc="-Iengine/src/inkling2/cuda -Iengine/include -I$B/strata_geometry"
nvcc -O3 -arch=sm_86 -std=c++20 --expt-relaxed-constexpr $inc \
  -DINK_VERIFY_IQ_CPU_REFERENCE engine/src/inkling2/cuda/ink_verify_iq_test.cu \
  "$B/libstrata_quant.a" -lcublas -lgomp -o "$TMPDIR/g32test"
nvcc -O3 -arch=sm_86 -std=c++20 --expt-relaxed-constexpr $inc \
  downstream/inkling/test_tc_verify.cu -lcublas -o "$TMPDIR/tctest"
"$TMPDIR/g32test"
"$TMPDIR/tctest"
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
