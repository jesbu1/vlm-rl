#!/usr/bin/env bash
# Zero-shot code-writer baselines (env=metaworld_code, docs/harness/aspire.md): serve MODEL with vLLM on the visible GPUs
# (tensor parallel over all of them), then run scripts/probe_zero_shot.py once per mode on ML10's training and held-out
# tasks; results in OUT/<mode>/metrics.json (+ transcripts).
#   scripts/probe_code_writer.sh Qwen/Qwen3.5-9B runs/probe/code-q35-9b none "greedy sample think"
# LIBRARY: metaworld (the skill library in the prompt) | none. Modes: greedy (T 0), sample (T 1.0), think (native thinking,
# T 0.6, top-p 0.95, 8192 tokens). EPISODES (default 100) per set; ADAPTER: a LoRA dir to serve instead of the base.
set -euo pipefail
MODEL=${1:?model}; OUT=${2:?out dir}; LIB=${3:-none}; MODES=${4:-greedy sample think}
EPISODES=${EPISODES:-100}
NG=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
GPUS=$(python -c "print(','.join(str(i) for i in range($NG)))")
PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
mkdir -p "$OUT"
ENABLE_LORA=0 GPU_UTIL=${GPU_UTIL:-0.88} MAX_LEN=${MAX_LEN:-32768} scripts/launch_vllm.sh "$MODEL" "$PORT" "$GPUS" \
  --mm-processor-cache-gb 0 --tensor-parallel-size "$NG" > "$OUT/vllm.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null || true' EXIT
EK="{\"benchmark\": \"ML10\", \"library\": \"$LIB\", \"workers\": ${WORKERS:-12}}"
for mode in $MODES; do
  case $mode in
    greedy) A=(--temperature 0 --max_new_tokens 2048) ;;
    sample) A=(--temperature 1.0 --max_new_tokens 2048) ;;
    think)  A=(--thinking --temperature 0.6 --top_p 0.95 --max_new_tokens 8192) ;;
    *) echo "unknown mode $mode"; exit 1 ;;
  esac
  python scripts/probe_zero_shot.py --model "$MODEL" --vllm_url "http://localhost:$PORT" --env metaworld_code \
    --env_kwargs "$EK" --sets "train_tasks=train:$EPISODES,heldout_tasks=test:$EPISODES" --max_frames 1 \
    --on_invalid terminate --transcripts_per_task 4 --request_timeout 7200 "${A[@]}" --out "$OUT/$mode" \
    > "$OUT/$mode.log" 2>&1 || echo "probe $mode failed (see $OUT/$mode.log)"
  python -c "import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[2], {k: round(v, 3) for k, v in m.items() if k.endswith('/success') and '/task/' not in k})" "$OUT/$mode/metrics.json" "$mode" || true
done
