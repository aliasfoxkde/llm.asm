#!/bin/bash
# Inkling 2 Mini pi harness adapter on HF Jobs: one h200x2 job, one vLLM (GPU 0) serving the quantized checkpoint and
# the adapter versions, one LoRA AsyncGRPO trainer (GPU 1) on the BF16-dequantized model.
#
# The Qwen3.8-27B pi recipe, thinking off (Qwen3.8-27B/train_hf_jobs.sh), with what Inkling needs:
#   - TRL: upstream at trl.patch's base with trl.patch applied (the async-grpo-shared-vllm fork plus Inkling tree
#     packing and the adapter rename for vLLM), built into a wheel here and read from the bucket
#   - transformers 5.24.0 (first with Inkling 2 Loop) and a vLLM nightly (`inkling2_loop`, tool and reasoning parsers)
#   - LoRA on the language model's attention projections only (experts stay frozen), the four vLLM serves LoRA on
#   - thinking off: Inkling's chat template has no `enable_thinking`, effort "none" is 0
#
#   bash train_hf_jobs.sh                                                        full run, pi
#   HARNESS=hermes bash train_hf_jobs.sh                                         hermes
#   HARNESS=opencode MAX_STEPS=3 GRAD_ACCUM=2 MAX_INFLIGHT=32 bash train_hf_jobs.sh    smoke run, another harness
#   HARNESS=deepseek-harness bash train_hf_jobs.sh                              DeepSeek Harness, effort none as the others
#   TRAIN_GPUS=3 EFFORT=low TEMPERATURE=1.0 bash train_hf_jobs.sh                 h200x4: the trainer on 3 GPUs
#
#   TRAIN_GPUS   trainer GPUs, default 1 (h200x2). More than 1 runs data parallel, one full model per GPU
#                (launcher_train_fsdp.py, from ../Qwen3.8-Flash-Next/make_launcher_fsdp.py, starts one process per GPU):
#                each micro-batch is one packed row per GPU, so a step trains on TRAIN_GPUS times the tasks at the same
#                GRAD_ACCUM
#   EFFORT       reasoning effort, as train_slurm.sh: none (default) or low, medium, high; other than none, 16k output
#                tokens a call
#   MIX_SPLIT    `REPO:N` mixed into SPLIT, default the 300 TermGrade tasks; MIX_SPLIT= for SPLIT alone
#   MAX_MODEL_LEN  vLLM's window, default TOKEN_BUDGET (32768)
#   TEMPERATURE  sampling temperature, default 0.8 (Inkling's generation_config: 1.0)
#   PRESET       effort-none (default, the variables above) or pi-adapted: the run behind
#                harness-hub/Inkling-2-Mini-pi-adapted (step 100), as defaults that any variable still overrides
#   TASK_IDS     a file in this folder listing the task folders of SPLIT to train on, one per line (pi-adapted:
#                pi_adapted_tasks.txt); empty for SPLIT's first N_TASKS (default 1000)
#   GPU          the job's GPU type, default h200 (h200x(TRAIN_GPUS+1)); pi-adapted's 65536-token window needs b200
#
#   PRESET=pi-adapted bash train_hf_jobs.sh                                    the released pi adapter, b200x4
set -euo pipefail

# pi-adapted: reasoning effort high (the chat template's default), temperature 1.0, 65536-token window with 32768
# output tokens a call, the 1,431 UltraTerminals tasks of pi_adapted_tasks.txt (531 SWE-smith and Tasksmith coding
# tasks, 900 Cedar/OpenFGA cyber tasks, interleaved), 16 gradient-accumulation steps, the tool-efficiency bonus fading
# out at 30 tool calls and a length penalty on correct rollouts (0.2 x min(1, tokens / 65536)). The released adapter is
# step 100 of this run, trained on 4 B300 GPUs (vLLM on 2, tensor parallel, the trainer on 2); on HF Jobs, vLLM runs on
# one GPU and the trainer on 3
PRESET="${PRESET:-effort-none}"
if [ "$PRESET" = pi-adapted ]; then
    : "${HARNESS:=pi}" "${EFFORT:=high}" "${TEMPERATURE:=1.0}" "${GRAD_ACCUM:=16}" "${MAX_INFLIGHT:=96}"
    : "${TOKEN_BUDGET:=65536}" "${MAX_OUTPUT_TOKENS:=32768}" "${GPU:=b200}" "${TRAIN_GPUS:=3}" "${MAX_STEPS:=100}"
    : "${SPLIT:=harness-hub/UltraTerminals@24e4ce50aeb68d33563f219613028c06c38591d2}"
    : "${MIX_SPLIT=}" "${TASK_IDS:=pi_adapted_tasks.txt}" "${N_TASKS:=1431}"
    : "${TRAIN_EXTRA:=--tool-budget 30 --length-penalty-weight 0.2 --length-budget 65536}"
elif [ "$PRESET" != effort-none ]; then
    echo "PRESET=$PRESET: effort-none or pi-adapted" >&2
    exit 1
fi
GPU="${GPU:-h200}"

BUCKET="${BUCKET:-ybelkada/harbor-evals}"
HARNESS="${HARNESS:-pi}"  # pi, opencode, hermes or deepseek-harness
SPLIT="${SPLIT:-harness-hub/scale800-harbor@56c7f75d01f70859ec1354e97866e32a175c1a40}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
MAX_INFLIGHT="${MAX_INFLIGHT:-64}"
MAX_STALENESS="${MAX_STALENESS:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"  # the final runs' (474235, 489796): 16 gave 3-5 groups a step
MAX_STEPS="${MAX_STEPS:-1000}"
TRAIN_EXTRA="${TRAIN_EXTRA:-}"
# Another Harbor dataset's first N tasks, mixed in (`REPO:N`); empty trains on SPLIT alone
MIX_SPLIT="${MIX_SPLIT-harness-hub/termgrade-train-harbor:300}"
MIX_ARGS=()
[ -n "$MIX_SPLIT" ] && MIX_ARGS=(--mix-split "$MIX_SPLIT")
TRAIN_GPUS="${TRAIN_GPUS:-1}"
TEMPERATURE="${TEMPERATURE:-0.8}"
EFFORT="${EFFORT:-none}"
# 65536 ran out of memory on an H200 trainer, which holds the whole model even data parallel
TOKEN_BUDGET="${TOKEN_BUDGET:-32768}"
# vLLM's window, default the token budget: a larger one lets rollouts grow past what the trainer keeps (it drops them)
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$TOKEN_BUDGET}"
if [ "$EFFORT" = none ]; then
    MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-8192}"; THINKING_ARGS=(--no-responses-thinking)
else
    # Half the window: a call asking for the whole window would leave no room for its prompt
    MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-16384}"; THINKING_ARGS=()
fi
# vLLM on GPU 0, the trainer on the next TRAIN_GPUS
TRAIN_DEVICES="$(seq 1 "$TRAIN_GPUS" | paste -sd, -)"  # not `seq -s,`: macOS leaves a trailing comma
LAUNCHER=launcher_train.py
[ "$TRAIN_GPUS" -gt 1 ] && LAUNCHER=launcher_train_fsdp.py
MAX_NUM_SEQS=$((2 * MAX_INFLIGHT))
MAX_LORAS=$((MAX_STALENESS + 2))
# The nightly that served Inkling 2 Mini with runtime LoRA in inkling_vllm_check.sh / inkling_parity_check.sh
VLLM_COMMIT="${VLLM_COMMIT:-b976fff86af82c559b19aa676f52ea193eb0c188}"
TRACKIO_SPACE_ID="${TRACKIO_SPACE_ID:-ybelkada/async-grpo-harbor}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
[ "$TRAIN_GPUS" -gt 1 ] && python3 "$HERE/../Qwen3.8-Flash-Next/make_launcher_fsdp.py" "$SCRIPTS/launcher_train.py"

# TRL: upstream at the patch's base, with the patch applied
TRL_BASE=d115286bc5aef8d346e8510bfe312803c7881c4a
TRL_SRC="$(mktemp -d)"
git -C "$TRL_SRC" init -q
git -C "$TRL_SRC" fetch -q --depth 1 https://github.com/huggingface/trl "$TRL_BASE"
git -C "$TRL_SRC" checkout -q FETCH_HEAD
git -C "$TRL_SRC" apply "$HERE/trl.patch"
WHEELS="$(mktemp -d)"
uv build --wheel --out-dir "$WHEELS" "$TRL_SRC" > /dev/null
WHEEL="$(basename "$(ls "$WHEELS"/trl-*.whl)")"
hf buckets cp "$WHEELS/$WHEEL" "hf://buckets/$BUCKET/wheels/inkling/$WHEEL"
hf buckets cp "$HERE/async_grpo_harbor.py" "hf://buckets/$BUCKET/inkling_async_grpo_harbor.py.txt"
hf buckets cp "$SCRIPTS/atif_harbor.py" "hf://buckets/$BUCKET/atif_harbor.py"
TASK_ARGS=()
if [ -n "${TASK_IDS:-}" ]; then
    hf buckets cp "$HERE/$TASK_IDS" "hf://buckets/$BUCKET/inkling_$TASK_IDS"
    TASK_ARGS=(--task-ids "/outputs/inkling_$TASK_IDS")
fi
# DeepSeek Harness's agent class, which the launcher adds to OpenEnv, and the effort it sends on every call
DSH_ARGS=()
if [ "$HARNESS" = deepseek-harness ]; then
    hf buckets cp "$SCRIPTS/deepseek_harness.py" "hf://buckets/$BUCKET/deepseek_harness.py.txt"
    DSH_ARGS=(--deepseek-harness-module /outputs/deepseek_harness.py.txt --deepseek-harness-effort none)
fi

hf jobs uv run --detach \
    --flavor "${GPU}x$((TRAIN_GPUS + 1))" --image huggingface/trl --secrets HF_TOKEN --timeout "${JOB_TIMEOUT:-96h}" \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$SCRIPTS/$LAUNCHER" -- \
    --data-root /outputs --trl-wheel "/outputs/wheels/inkling/$WHEEL" --vllm-commit "$VLLM_COMMIT" \
    --pip-install "transformers==5.24.0 triton==3.7.1 safeagents@git+https://github.com/huggingface/safeagents@5e683fa atif-scan==0.8.15 rich markdown-it-py mdurl pygments" \
    --train-script-url file:///outputs/inkling_async_grpo_harbor.py.txt \
    --model thinkingmachines/Inkling-2-Mini --harness "$HARNESS" --split "$SPLIT" --n-tasks "${N_TASKS:-1000}" \
    ${TASK_ARGS[@]+"${TASK_ARGS[@]}"} ${MIX_ARGS[@]+"${MIX_ARGS[@]}"} --interleave \
    --sandbox hf-sandbox --expose gradio \
    --vllm-device 0 --train-device "$TRAIN_DEVICES" \
    --tool-call-parser inkling --reasoning-parser inkling --max-model-len "$MAX_MODEL_LEN" \
    --vllm-extra-args="--enable-prefix-caching --max-num-seqs $MAX_NUM_SEQS --default-chat-template-kwargs '{\"reasoning_effort\": \"$EFFORT\"}'" \
    --max-inflight "$MAX_INFLIGHT" --max-lora-rank 32 --max-loras "$MAX_LORAS" \
    --max-output-tokens "$MAX_OUTPUT_TOKENS" ${THINKING_ARGS[@]+"${THINKING_ARGS[@]}"} \
    --reward-key correctness,reward --num-generations 8 \
    --gradient-accumulation-steps "$GRAD_ACCUM" --max-staleness "$MAX_STALENESS" --token-budget "$TOKEN_BUDGET" \
    --max-completion-length "$MAX_OUTPUT_TOKENS" --agent-step-limit 50 --agent-timeout 1800 --temperature "$TEMPERATURE" \
    --lora-r 32 --lora-target-modules '.*language_model.*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear' \
    --learning-rate "$LEARNING_RATE" --tool-efficiency-weight 0.1 \
    --safeagents --safeagents-plugin /outputs/atif_harbor.py:checks \
    --max-steps "$MAX_STEPS" --save-steps 10 --save-total-limit 0 \
    --trackio-space-id "$TRACKIO_SPACE_ID" ${DSH_ARGS[@]+"${DSH_ARGS[@]}"} $TRAIN_EXTRA
