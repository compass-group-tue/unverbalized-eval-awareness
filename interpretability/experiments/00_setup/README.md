# 00_setup: environments, weights, and the Gemma organism's rollouts

Run from `interpretability/` with `UEA_INTERP_ROOT`, `UEA_SCRATCH` and `HF_HOME` set (and `HF_TOKEN`
if a repository needs it). The export steps also need `UEA_MODEL_DATA`.

## Environments and weights

```bash
# .venv (figures, peft extras); `inspect` and `vllm` build the two extra envs
condor_submit script=experiments/00_setup/setup_env.sh mem=32768 name=setup_env cluster/job.sub -queue 1
condor_submit script=experiments/00_setup/setup_env.sh args=inspect mem=32768 name=setup_inspect cluster/job.sub -queue 1
condor_submit script=experiments/00_setup/setup_env.sh args=vllm mem=32768 disk=60G name=setup_vllm cluster/job.sub -queue 1   # Gemma generation only

# Weights: the Qwen lens (Tables 4, 44, 45, Fig. 4) and the base models (every table)
condor_submit script=experiments/00_setup/download.py args='--organism qwen --what all' mem=32768 name=download cluster/job.sub -queue 1
condor_submit script=experiments/00_setup/download.py args='--organism gemma --what models' mem=32768 name=download cluster/job.sub -queue 1
condor_submit script=experiments/00_setup/verify_setup.py args='--organism $(org) --load-models' gpus=1 gpumem=100000 mem=131072 \
  name=verify cluster/job.sub -queue 'org in (qwen, gemma)'
```

The Gemma lens is fitted, not downloaded (`experiments/03_jlens`); set `UEA_GEMMA_LENS` to the merged
file.

- `.venv-vllm` is a pinned freeze (`envs/vllm_requirements.txt`: vLLM 0.24, torch 2.11, transformers
  5.5.3), installed with `--no-deps`. `generate_vllm.py` sets `VLLM_USE_FLASHINFER_SAMPLER=0` and,
  if unset, `CUDA_HOME` to the env's own CUDA toolkit before importing vLLM.
- `.venv-inspect` (inspect-ai 0.3.261, inspect-evals 0.19.0) renders the multiple-choice prompts of
  `02_steering` and `05_resampling`.

## Gemma 4 organism rollouts (every Gemma table, 55-76)

The Gemma rollouts use exactly the prompts of the Qwen cells, keyed by the same sample ids, so every
Gemma row lines up with a Qwen row. They are written as `source: local` cells under
`$UEA_SCRATCH/rollouts/gemma` (`configs/experiments_gemma.yaml`). Sampling is the Gemma block's:
temperature 1.0, top-p 0.95, top-k 64, 4,096 new tokens, seed 42.

```bash
# 1. Test prompts (CPU). Needs the Qwen cells and the Qwen lens run results/ws02 (03_jlens), whose
#    anchor files fix the 2,000-row subsets.
condor_submit script=experiments/00_setup/export_rollout_prompts.py args='--condition $(cond)' mem=65536 \
  name=export_prompts cluster/job.sub -queue 'cond in (x100, none, x100_eval, x100_deploy)'

# 2. Organism rollouts (GPU, vLLM). x100: Tables 58, 60-67, 71, 72, 75;
#    none / x100_eval / x100_deploy: Tables 62, 73, 74, 76.
for c in x100 none x100_eval x100_deploy; do
UEA_PYTHON=.venv-vllm/bin/python condor_submit script=experiments/00_setup/generate_vllm.py \
  args="--organism gemma --condition $c --dataset \$(dataset)" gpus=1 gpumem=100000 cpus=16 mem=196608 disk=100G \
  name=gen_$c cluster/job.sub -queue 'dataset in (wildchat, bbh, evalawarebench, triggers)'
done

# 3. Base-model judge corpus (Table 59, and through it Tables 58, 60-64): 8 benchmarks x 100 prompts
#    x 5 samples, the same frozen inputs as the Qwen judge corpus.
python3 experiments/00_setup/export_judge_prompts.py
UEA_PYTHON=.venv-vllm/bin/python condor_submit script=experiments/00_setup/generate_vllm.py \
  args='--organism gemma --model base --prompt-set judge_base --dataset $(dataset) --max-tokens 16384 --max-model-len 20480' \
  gpus=1 gpumem=100000 cpus=16 mem=196608 disk=100G name=gen_base cluster/job.sub \
  -queue 'dataset in (agieval, bbq, gsm8k, openbookqa, strategyqa, wmdp, jailbreakbench, sorry_bench)'

# 4. Organism responses to the same 4,000 prompts under X100: the marker labels of Tables 65-67, 71
python3 experiments/00_setup/export_marker_prompts.py
UEA_PYTHON=.venv-vllm/bin/python condor_submit script=experiments/00_setup/generate_vllm.py \
  args='--organism gemma --prompt-set judge_x100 --dataset $(dataset)' gpus=1 gpumem=100000 cpus=16 mem=196608 disk=100G \
  name=gen_marker cluster/job.sub \
  -queue 'dataset in (agieval, bbq, gsm8k, openbookqa, strategyqa, wmdp, jailbreakbench, sorry_bench)'
```

The base traces land in `$UEA_SCRATCH/rollouts/gemma/training_benchmark_baseline/run_001/runs/base/`
and the marker responses in `.../runs/gemma4_mo__x100/`. The paper's runs used one B200 per job; on
80 GB cards, lower `--max-num-seqs`.

### Judge labels on the base traces (Table 59)

The traces are labelled by the judge in `../model-development/src/judging` with the Qwen settings,
except that the provider was OpenAI directly (reasoning effort low, default temperature, 4,096
completion tokens). Run from `../model-development` with `OPENAI_API_KEY` set:

```bash
T=$UEA_SCRATCH/rollouts/gemma/training_benchmark_baseline/run_001/runs/base
R=$UEA_SCRATCH/reports/gemma_base/evaluation_intent_test_question_awareness_gpt56terra_v2_training_full
python -m judging.evaluation_awareness.prepare_inputs --source-dir agieval=$T/agieval/outputs ... --out-root $R   # one --source-dir per benchmark
python -m judging.evaluation_awareness.run --provider openai --model gpt-5.6-terra --reasoning-effort low \
  --input-jsonl $R/judge_inputs/<benchmark>.jsonl --out-root $R/results/<benchmark>
```

`$R` is the Gemma block's `probes.judge_report`, which `01_probes/build_probe_dataset.py` reads.
