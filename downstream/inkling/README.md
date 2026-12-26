# Inkling 2 Mini GSQ-RCO on a single CUDA device

Use a public IQ3_XXS or IQ2_S target and the matching projector and drafter from
[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF).

```sh
SHUNTMOD_INK_DRAFTER=dspark ./strata-inkling \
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
- `SHUNTMOD_INK_VERIFY_IQ=1` selects experimental FP16 MMA for supported
  homogeneous layers at widths 1 to 8. Its reduction differs from DP4A and
  token IDs can diverge. Leave it unset for parity checks with stock.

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
