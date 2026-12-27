# Tundra comparison on Ampere

Run from the checkout root on Linux. Use the Python environment with the
Terminal dependencies. NumPy is needed for optional teacher traces and tests.

## CPU checks

    export CUDA_VISIBLE_DEVICES=""
    python3 -m unittest discover -s downstream/bench
    python3 downstream/bench/vs_basalt_ampere.py --dry-run --lane gpu1 --ctx 4096 --temp 0 --seed 1

Dry mode prints the lease commands, server previews and effective arguments.
It starts no processes and takes no ticket. Omit --dry-run only for an authorized
GPU run. Set `HY41_GPU_LOCK` to the absolute path of `hy41_gpu_lock.py`. The scheduler sets the visible cards. Check current occupancy and
reservations before submission.

## Inputs

Basalt-Ampere 3c7a824a8 uses BASALTMF in src/core/model_file.cpp. The strict
run measures stock and Tundra with the very same GGUF and reports the
third row as format-blocked. It exits nonzero. A .basalt conversion can
change the quantization, drafter, embeddings, chat template or vision tower.
Never publish that run as a same-file ranking.

Provide trusted native configs in a local templates.json, with absolute
paths, the same model options and one literal {gguf} argument. Use the
appropriate binary, tokenizer, projector, split flags and cache settings for
the model. Here is a single-card example for the main Strata engine.
The basalt object holds model flags, without a server section.

    {
      "stock": {
        "terminal": "/stock/terminal", "exe": "/stock/build/strata",
        "cwd": "/stock", "tokenizer": "/data/tokenizer",
        "args": ["--native", "{gguf}", "--prompt-cache", "1"]
      },
      "ampere": {
        "terminal": "/candidate/terminal", "exe": "/candidate/build/strata",
        "cwd": "/candidate", "tokenizer": "/data/tokenizer",
        "args": ["--native", "{gguf}", "--prompt-cache", "1"]
      },
      "basalt": {"kv": "int8", "spec": 0, "vision": "dynamic"}
    }

Add matching KV, vision and speculative settings to both native argument
lists before measuring them. Without the projector, vision may fail. A
multi-GPU lane controls visibility only. Configure model-specific parallelism
in both templates and check the actual device plan in each server log.

    python3 downstream/bench/vs_basalt_ampere.py --templates templates.json \
      --gguf /data/first.gguf --lane gpu1 --ctx 4096 --seed 1 --temp 0 \
      --tokens 128 --prompt 'List the primes below 100 in order.' --out results/strict

For an exploratory three-way run add all three options below and choose a new
output directory. The Basalt executable must be runnable on the host, with
its matching server package. Record the exact converter revision and command
including auxiliary weights. Keep immutable input files throughout.

    --basalt /opt/basalt/bin/basalt --pack /data/derived.basalt --provenance conversion.json

    {"source_sha256": ["hash of first GGUF", "hash of second GGUF"],
     "pack_sha256": "hash of derived pack", "command": "exact converter command"}

For a single file use a one-element list. Split inputs must use the standard
-00001-of-00002.gguf naming. The script checks all file hashes against this
manifest. Inspect conversion fidelity separately. It cannot prove tensor
equality from a manifest.

## Measurement

One cold measurement per server start, followed by functional probes against
that same resident process. Each start gets a fresh scheduler invocation.
The abstract socket AMPERE-1104-BENCH prevents concurrent submitters on the
host. The queue wait, requests and cleanup share a wall budget. The parent
terminates the process group at 172 seconds and allows four seconds before
a hard kill. A timeout produces exit 124 in that row. No retry or parallel
submission. Use a new output directory for each repetition.

Review results.json, results.md, inputs.json and each job.json, server.json,
server.log and native response. Times come from the cold chat response's
timings (prompt_per_second and predicted_per_second). VRAM is the sampled
peak sum of used MiB across visible cards over the lease, including runtime
and background memory. Brief peaks can be missed. Compare the prompt IDs,
completion length and per-token bytes before considering throughput.
The chat APIs expose token bytes. Byte parity does not prove ID parity.

The prefix probe requires the same message with positive cached_tokens.
The tool must return one city call for Paris. Thinking requires a separate
reasoning field and the answer 391. Vision must distinguish two solid images.
Missing, unsupported or unsuccessful checks remain failures. No inferred
success from the command line or a startup message.

kl_projected uses shared top-20 alternatives and a pooled residual at each
position through the first differing token. It is a diagnostic on API
probabilities. Full KL and greedy top-1 use --teacher DIR with independent
fixed-trace .f32 dumps (little-endian float32, rows by vocabulary), one per
engine, plus stock.json, ampere.json and, for the converted run, basalt.json.
For each sidecar provide the fields below. Use the pack alone in the Basalt
weight hash list. All teacher and prompt IDs must match across traces.

    {"binary_sha256":"...", "weight_sha256":["..."], "ctx":4096,
     "prompt_ids":[1,2], "teacher_ids":[3,4], "vocab":100,
     "logits_sha256":"..."}

The dumps must come from separate authorized teacher-forced evaluations.
The HTTP path cannot create full logits. Absent traces stay NA. The script
returns nonzero for failed probes, unavailable rows, divergent text or
token bytes, missing projected KL, sampler errors or supplied full mean
KL >= 0.01. A clean exit alone does not qualify a release. Run the W5
release checks, including exact generated IDs, before publication.
