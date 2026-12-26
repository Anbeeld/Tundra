#!/usr/bin/env bash
# Run from a new result directory after the owner releases ALL four devices.
# NANO_BIN and GLIMMER_BIN are absolute paths with their matching probes beside them.
set -euo pipefail
: "${NANO_BIN:?}" "${GLIMMER_BIN:?}" "${HOT:?}" "${GLIMMER_IDS:?P1_code.json}" "${NANO_IDS:?one CSV prompt file}"
: "${NANO_MODEL:=/mnt/ssd/models/mistral-5-nano/mxfp4}"
: "${MUSE:=/mnt/ssd/models/muse-glimmer-1.5}"
: "${LOCK:=/mnt/nvme/projects/hy41-strata-opt/hy41_gpu_lock.py}"
[[ ${WAVE2_RELEASED:-} == yes ]] || { echo "Set WAVE2_RELEASED=yes after authorization"; exit 2; }
probe_path() {
  local dir
  dir=$(dirname "$1")
  if [[ -x "$dir/$2" ]]; then echo "$dir/$2"; else echo "$dir/$3"; fi
}
for f in "$NANO_BIN" "$GLIMMER_BIN" "$(probe_path "$NANO_BIN" shuntmod-nano-tp-probe nc_tp_probe)" "$(probe_path "$GLIMMER_BIN" shuntmod-glimmer-tp-probe tp_probe)"; do
  [[ -x "$f" ]] || { echo "Missing $f"; exit 2; }
done
ids=$(head -n1 "$NANO_IDS")
[[ $ids =~ ^[0-9]+(,[0-9]+)*$ ]]
out=$(mktemp -d "$PWD/wave2.XXXXXXXX")
echo "Logs in $out"
locked() {
  local mask=$1; shift
  python3 "$LOCK" run --lane all4 --owner AMPERE-1104-W2 --timeout 2700 --check-idle -- \
    env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$mask" \
    timeout -k 4s 170s flock -w 4 -x /tmp/mistral5-gpu.lock "$@"
}
for cards in 2 3 4; do
  case $cards in
    2) mask=0,1
       conf=(--placement split --split-fast --cpu-q8 --cpu-threads 24 --expert-profile "$HOT"
             --chunk 256 --stage-min 128 --stage-batch 4 --vram-reserve-gb 0.50 --tp-mx-q8 0
             --route-packet --split-early-cpu --fixed-slots 442 --last-slots 456);;
    3) mask=0,1,2
       conf=(--placement split --split-fast --chunk 1024 --tp-mx-q8 0 --graphs --split-pipe --cpu-threads 1);;
    4) mask=0,1,2,3
       conf=(--placement tp4 --graphs --chunk 2048 --tp-replicate-shared 1 --tp-local 1 --tp-stripes 16
             --tp-rsag 1 --tp-wire fp32 --tp-pp-bf16 1 --tp-mx-q8 1 --tp-pack 1 --tp-parallel 1
             --tp-wide 1 --tp-wide-verify 1 --cpu-threads 1);;
  esac
  for mtp in 0 1; do
    extra=()
    if (( cards == 2 && mtp )); then extra+=(--draft-slots 512); fi
    if [[ -n ${NANO_CVEC:-} ]]; then extra+=(--cvec "$NANO_CVEC" --cvec-scale 0.7 --cvec-layers 8 35); fi
    f=$out/n$cards.$mtp
    printf 'GEN 256 temperature=0 %s\n' "$ids" | locked "$mask" env CUDA_SCALE_LAUNCH_QUEUES=4x \
      "$NANO_BIN" --gpus "$cards" --model "$NANO_MODEL" --ctx 8704 --stable --dense-quant q6all \
      --tp-wy 1 --mtp "$mtp" --mtp-depth 3 --freeze-cache "${conf[@]}" "${extra[@]}" --serve >"$f.log" 2>&1
    grep '^DONE ' "$f.log"
    grep '^T ' "$f.log" >"$f.ids"
  done
  cmp "$out/n$cards.0.ids" "$out/n$cards.1.ids"
  (( cards == 3 )) && continue
  for mode in serial graph; do
    extra=()
    if [[ $mode == graph ]]; then extra+=(--draft-gguf "$MUSE/gsq-rco-gguf/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"); fi
    if [[ -n ${GLIMMER_CVEC:-} ]]; then extra+=(--cvec "$GLIMMER_CVEC"); fi
    echo "$cards $mode a16 fp32 128 $GLIMMER_IDS" >"$out/g$cards.$mode.plan"
    locked "$mask" "$GLIMMER_BIN" "$MUSE" --gguf "$MUSE/gsq-rco-gguf/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" \
      "${extra[@]}" "$out/g$cards.$mode.plan" >"$out/g$cards.$mode.log" 2>&1
  done
  python3 - "$out/g$cards." <<'PY'
import json,sys
def load(mode):
    rows=[json.loads(l) for l in open(sys.argv[1]+mode+".log") if l.startswith('{"tp"')]
    if len(rows)!=1 or not rows[0]["ids"]: raise SystemExit("No complete run")
    print(mode,rows[0]["tok_s"])
    return rows[0]["ids"]
if load("serial")!=load("graph"): raise SystemExit("DFlash mismatch")
PY
done
