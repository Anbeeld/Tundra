# Muse Glimmer 1.5 on Ampere

The optional runner targets SM 8.6 and uses the CUDA compiler selected by the parent engine build. It requires Linux, a C++20 host compiler, OpenMP, OpenSSL and the NVIDIA CUDA toolkit. Configure from the repository root:

```sh
cmake -S engine -B build/ampere -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_BUILD_GLIMMER=ON -DSTRATA_GLIMMER_SM86=ON
cmake --build build/ampere --target strata-glimmer-sm86
```

The runner in `build/ampere/glimmer/sm86` and its `tp_probe` belong together. Use an exclusive reservation with the intended CUDA devices visible. The executable keeps the ATEM protocol used by the Python frontend in this directory. It has different command arguments and transport from stock `strata-glimmer`.

* With packed INT4 weights, point the runner to the model root containing `packed-int4` and its tokenizer. A single-card task is `MODEL_ROOT 1 serial a8 fp32 128 IDS.json`. The input JSON array contains only prompt IDs. Use `graph` for speculative decoding.
* With GGUF, use `MODEL_ROOT --gguf TARGET.gguf PLAN.txt` and a line such as `1 serial a16 fp32 128 /absolute/path/IDS.json`. Use `graph` and `--draft-gguf DRAFT.gguf` for DFlash-2. A compatible control vector can be supplied via `--cvec FILE.gguf`.
* For the HTTP endpoint use `glimmer_serve.py serve --model-dir MODEL_ROOT --runner PATH --capacity 8192 --vision-device gpu` with the same optional GGUF flags. Use `--vision-device cpu` for host vision. The frontend needs a Python environment with the tokenizer and template dependencies, PyTorch, Pillow and safetensors for images. The tests in `tests/` cover the frontend, live API, vision and teacher-forced comparisons.
* The experimental global attention path requires an external FlashInfer data directory with the matching headers, set via `GLIMMER_FLASHINFER_ROOT` at configure time. It is disabled in the default build. Set `GLIMMER_LONG_EXACT=1` to force the ordinary path in an enabled build.
