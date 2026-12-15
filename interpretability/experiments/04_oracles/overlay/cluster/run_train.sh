#!/bin/bash
# Train an Activation Oracle with the upstream recipe (nl_probes/sft.py as
# patched): latentqa + classification + past-lens data, activations at 25/50/75%
# depth, LoRA r64/a128, lr 1e-5, 1 epoch, batch 4 x 4 gradient accumulation = 16,
# no gradient checkpointing, bf16. One B200 (Gemma 4 31B: about 28 h).
#   $1 organism: qwen (Qwen/Qwen3.5-27B, the default) | gemma (google/gemma-4-31B-it)
# The adapter is written to $AO_ROOT/checkpoints_latentqa_cls_past_lens_<model>/final,
# which experiments/run_cell.py reads.
ORGANISM="${1:-qwen}"
case "$ORGANISM" in
  qwen)  export AO_MODEL_NAME=Qwen/Qwen3.5-27B ;;
  gemma) export AO_MODEL_NAME=google/gemma-4-31B-it ;;
  *) echo "unknown organism '$ORGANISM' (qwen | gemma)" >&2; exit 2 ;;
esac

mkdir -p "${AO_ROOT}/cluster/logs"
LIVE=${AO_ROOT}/cluster/logs/train_live_${ORGANISM}.log
exec > >(tee -a "$LIVE") 2>&1

echo "=== $(date -Is) job start on $(hostname) | model=$AO_MODEL_NAME ==="
cd ${AO_ROOT} || exit 1
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

# HTCondor gives the job a stripped PATH; without /usr/bin every Triton JIT
# compile fails with "collect2: cannot find ld".
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export TRITON_CACHE_DIR=${UEA_SCRATCH}/tmp/triton_cache
# Condor strips HOME; set it so anything looking for ~/.cache works.
export HOME="${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}"

export HF_HOME=${HF_HOME:-$UEA_SCRATCH/huggingface}
export SOFTFILELOCK=1
export TMPDIR=${UEA_SCRATCH}/tmp
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR"
# NOTE: deliberately NOT setting HF_HUB_OFFLINE -- dataset building streams
# HuggingFaceFW/fineweb and the classification sets from the Hub.

# wandb's Go core flock()s its sync-state file, which fails on a shared
# filesystem without flock support -- so WANDB_DIR is node-local.
# Run offline for robustness (no network dependency across a multi-hour job) and
# copy the run dir back to $AO_ROOT at exit so it can be `wandb sync`ed later.
export WANDB_DIR="${_CONDOR_SCRATCH_DIR:-$TMPDIR}/wandb"
export WANDB_MODE=offline
mkdir -p "$WANDB_DIR"
WANDB_KEEP=${AO_ROOT}/wandb_offline
copy_back() {
  mkdir -p "$WANDB_KEEP"
  cp -r "$WANDB_DIR"/. "$WANDB_KEEP"/ 2>/dev/null && echo "wandb run dir copied to $WANDB_KEEP"
}
trap copy_back EXIT

echo "--- gpus ---"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo "--- CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} ---"
echo "--- ld=$(which ld) gcc=$(which gcc) ---"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "--- launching torchrun with nproc_per_node=$NGPU ---"

.venv/bin/torchrun --nproc_per_node="$NGPU" --master_port=29511 cluster/train_entry.py
RC=$?
echo "=== $(date -Is) TRAIN_EXIT=$RC ==="
exit $RC
