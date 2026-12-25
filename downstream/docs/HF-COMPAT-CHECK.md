# Check an existing run config

Run from a source checkout after installing `terminal/requirements.txt`.

```sh
python downstream/compat/check_hf_configs.py
python downstream/compat/check_hf_configs.py /path/to/trusted/run-config.json
python -m pytest -q downstream/compat tools/ampere_gate/test_brand.py
```

The first command reads three launch files from the local staging copy of
[the Qwen4 GSQ-RCO pack](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/tree/main/configs).
It also checks two small regression fixtures for the main engine's
`--prompt-cache` and the DeepSeek reader's `--vision-mode`. Those switches
belong to the engine arguments in JSON. The Terminal takes `serve --config`.
An HF Transformers `config.json` is a different format.

The checker runs the actual parser, planner and child environment builder
for a simulated Ampere target. It intercepts process creation. Every
original option group must survive once with the same values. Additional
defaults are allowed. Expect a failure if a family drops an obsolete flag,
a saved profile deliberately overrides it or an argument is redacted.
Review that difference before migrating. The test suite separately checks
the model card's environment settings and an OS child with no weights.

Keep `STRATA_*` settings or switch to `SHUNTMOD_*`. A process setting
overrides the config. Within either source the new spelling wins, including
`0`. The configured native executable keeps its old name. Update its path
if you moved the build. A passing plan does not check the native option
parser, weight files, hardware fit, feature behavior or speed. A pack
requiring a branch-specific engine still needs that engine until the
corresponding changes land and pass the model tests.
