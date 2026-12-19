#!/usr/bin/env bash
# LIBERO evaluations in one container (docker/Dockerfile.libero) or on a workstation: a straight-line simulator
# server per eval set, one vLLM server, and eval-only trainer runs of several adapters (greedy, zero-shot).
#
#   scripts/libero_job.sh <out dir> <sets> <tag>=<adapter|base> ...
#
# sets (comma-separated): main (192 episodes: training tasks, held out, LIBERO-PRO positions / objects / language),
# main96 (96 of them, the episodes of an RL run's evaluation every 10 steps: eval_episodes=96), plus (96 LIBERO-PLUS
# episodes, two halves), main_R (the main set rendered in the visual domain R). An adapter is a local dir or an s3://
# prefix; "base" evaluates the base model. Per run: <out>/<tag>_<set>/metrics.jsonl, summarized by
# scripts/libero_eval_summary.py. The server holds WORKERS x 2 task envs: 24 or more for the 48 tasks of a set, else
# workers swap envs mid-episode (vlmrl/flexpi/server.py) and a rebuilt env does not reproduce the episode's state.
# Env: GPU (vLLM + trainer, default 0), RENDER_GPUS (default 1), WORKERS (30), PORT (8795), VLLM_PORT (8011) or
#      PORT_BASE (PORT_BASE and PORT_BASE + 1: jobs sharing a host need their own),
#      MODEL (Qwen/Qwen3.5-4B), REASON (env_kwargs.reason, default none), MAX_NEW (max_new_tokens; 256 with a
#      reason, else 64), EXTRA (more Hydra overrides for every eval), FLEXPI_PY / FLEXPI_REPO / FLEXPI_RUN /
#      LIBERO_PRO / LIBERO_PLUS (set by the image), HDF5 (demonstrations; not needed for evaluation), WANDB_PROJECT
#      (log every eval run there, named eval-<tag>-<set>; unset: no wandb), VLLM_EXTRA (more `vllm serve` arguments),
#      ROLLOUT=hf (no vLLM: the trainer's own HF generation, GEN_BATCH per call; for models vLLM cannot serve here),
#      ROLLOUT=external (a vLLM already serving MODEL on VLLM_PORT, e.g. an RL job's: adapters load under their own
#      names; it is left running).
set -uo pipefail
OUT=$1; SETS=$2; shift 2
CODE=$(cd "$(dirname "$0")/.." && pwd)
GPU=${GPU:-0}; RENDER_GPUS=${RENDER_GPUS:-1}; WORKERS=${WORKERS:-30}
# cloud jobs can share a host (and its network): PORT_BASE (e.g. random per job) moves both ports
PORT=${PORT:-$(( ${PORT_BASE:-0} > 0 ? PORT_BASE : 8795 ))}; VLLM_PORT=${VLLM_PORT:-$(( ${PORT_BASE:-0} > 0 ? PORT_BASE + 1 : 8011 ))}
MODEL=${MODEL:-Qwen/Qwen3.5-4B}; REASON=${REASON:-none}
MAX_NEW=${MAX_NEW:-$([ "$REASON" = none ] && echo 64 || echo 256)}
TRAIN_PY=${TRAIN_PY:-python}
ROLLOUT=${ROLLOUT:-vllm}
export PYTHONPATH=$CODE${PYTHONPATH:+:$PYTHONPATH}       # this checkout, not an installed copy
export GIT_PYTHON_REFRESH=${GIT_PYTHON_REFRESH:-quiet}    # Flex-pi's eval module imports GitPython
mkdir -p "$OUT"
cd "$CODE"
echo "code $(cat "$CODE/VERSION" 2>/dev/null || git -C "$CODE" rev-parse HEAD 2>/dev/null)" | tee "$OUT/code_version.txt"

SP=""
start_server() {     # $1 LIBERO root, $2 domain (S | R), $3 log
  local dom=()
  [ "$2" != S ] && dom=(--domain "$2")
  PYTHONPATH=$CODE nohup "$FLEXPI_PY" -m vlmrl.flexpi.server --repo "$FLEXPI_REPO" \
      --ckpt "$FLEXPI_RUN/checkpoints/weights/step_010860.pt" --intrinsics "$FLEXPI_RUN/camera_intrinsics.json" \
      --libero-root "$1" ${HDF5:+--hdf5-dir "$HDF5"} --method straight --workers "$WORKERS" \
      --render-gpus "$RENDER_GPUS" --port "$PORT" "${dom[@]}" > "$3" 2>&1 < /dev/null &
  SP=$!
  until grep -q "serving\|Traceback" "$3"; do sleep 5; done
  grep -q Traceback "$3" && { echo "server failed: $3"; tail -20 "$3"; exit 1; }
  echo "server $SP up ($1, domain $2)"
}
stop_server() {      # this job's server and its own workers only
  local kids
  kids=$(ps -o pid= --ppid "$SP" | tr "\n" " ")
  kill "$SP"; sleep 10
  for p in $kids; do kill "$p" 2>/dev/null; done
  sleep 5
}
release() {          # end the previous eval's sessions (a reset of an empty set in the same group)
  $TRAIN_PY -c "from vlmrl.envs.remote import RemoteVecEnv; RemoteVecEnv('http://localhost:$PORT').reset([])"
}
half() {             # LIBERO-PLUS's 96 tasks in two halves of 48 (a worker holds at most two tasks' envs)
  $TRAIN_PY -c "import json; t = json.load(open('configs/libero/plus_tasks.json'))['tasks']; print(','.join(t[:48] if $1 == 0 else t[48:]))"
}
vlm_eval() {         # $1 tag, $2 adapter, $3 name, $4 episodes, $5 eval tasks ("" = the main set), $6 domain
  local extra=(eval_episodes="$4" env_kwargs.url="http://localhost:$PORT" vllm_url="http://localhost:$VLLM_PORT"
               ++env_kwargs.reason="$REASON" max_new_tokens="$MAX_NEW" ++env_kwargs.domain="$6")
  [ -n "$5" ] && extra+=("env_kwargs.eval_tasks=[$5]")
  [ "$2" != base ] && extra+=("init_adapter='$2'")
  [ "$ROLLOUT" = hf ] && extra+=(rollout_backend=hf gen_batch_size="${GEN_BATCH:-32}")
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU $TRAIN_PY scripts/train.py experiment=libero_flexpi bc_steps=0 steps=0 eval_every=1 \
      model="$MODEL" "${extra[@]}" ${EXTRA:-} out_dir="$OUT/$1_$3" wandb_run_name="eval-$1-$3" \
      > "$OUT/$1_$3.log" 2>&1
  echo "$1 $3: $(grep -c eval/success "$OUT/$1_$3/metrics.jsonl" 2>/dev/null || echo 0) evals"
}

VP=""
if [ "$ROLLOUT" = vllm ]; then
  GPU_UTIL=${GPU_UTIL:-0.42} MAX_LEN=${MAX_LEN:-16384} nohup scripts/launch_vllm.sh "$MODEL" "$VLLM_PORT" "$GPU" \
      --mm-processor-cache-gb 0 ${VLLM_EXTRA:-} > "$OUT/vllm.log" 2>&1 < /dev/null &
  VP=$!
  until curl -sf "http://localhost:$VLLM_PORT/v1/models" > /dev/null; do
    kill -0 $VP 2>/dev/null || { echo "vLLM failed"; tail -30 "$OUT/vllm.log"; exit 1; }
    sleep 10
  done
  echo "vLLM $VP up"
fi

for set in ${SETS//,/ }; do
  case $set in
    main)   start_server "$LIBERO_PRO" S "$OUT/server_main.log"
            for ta in "$@"; do vlm_eval "${ta%%=*}" "${ta#*=}" main 192 "" S; done; stop_server ;;
    main96) start_server "$LIBERO_PRO" S "$OUT/server_main96.log"
            for ta in "$@"; do vlm_eval "${ta%%=*}" "${ta#*=}" main96 96 "" S; done; stop_server ;;
    main_R) start_server "$LIBERO_PRO" R "$OUT/server_main_R.log"
            for ta in "$@"; do vlm_eval "${ta%%=*}" "${ta#*=}" main_R 192 "" R; done; stop_server ;;
    plus)   start_server "$LIBERO_PLUS" S "$OUT/server_plus.log"
            for h in 0 1; do
              release
              for ta in "$@"; do vlm_eval "${ta%%=*}" "${ta#*=}" plus$h 48 "$(half $h)" S; done
            done; stop_server ;;
    *) echo "unknown set $set"; exit 1 ;;
  esac
done
[ -n "$VP" ] && kill $VP
for ta in "$@"; do
  for s in ${SETS//,/ }; do
    for d in "$OUT/${ta%%=*}_$s"*; do
      [ -f "$d/metrics.jsonl" ] && $TRAIN_PY scripts/libero_eval_summary.py "$d/metrics.jsonl" \
          $([ "${s}" = plus ] && echo --categories configs/libero/plus_tasks.json) > "$d/summary.txt" 2>&1
    done
  done
done
echo LIBERO_JOB_DONE
