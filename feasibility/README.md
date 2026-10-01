# Feasibility check

A quick test run before the full codebase gets built. On the 93 multihop items that ship with jlens, it answers three questions for Llama 3.2 3B and Llama 3.1 8B Instruct:

1. Is there an accuracy gap between the models with no extra tokens?
2. Do 16 or 32 filler tokens move that gap?
3. Does the J-lens see the bridge concept, beating a null (another item's bridge concept)?

## One-time setup (login node)

```bash
# 1. Environment (jlens needs transformers>=5.5)
source ~/miniconda3/etc/profile.d/conda.sh
conda create -y -n jspace python=3.11 && conda activate jspace
pip install --index-url https://download.pytorch.org/whl/cu128 torch
pip install "transformers>=5.5" accelerate datasets pandas scipy pytest
pip install -e third_party/jacobian-lens

# 2. Model access: accept the licenses on the model pages
#    (meta-llama/Llama-3.2-3B-Instruct, meta-llama/Llama-3.1-8B-Instruct), then:
export HF_HOME=/home/msai/c250084/hf_cache
hf auth login
hf download meta-llama/Llama-3.2-3B-Instruct
hf download meta-llama/Llama-3.1-8B-Instruct

# 3. Lens-fitting prompts (wikitext)
cd feasibility && python prep_fit_prompts.py && cd ..
```

The 8B lens is already downloaded from `neuronpedia/jacobian-lens` to `/home/msai/c250084/hf_cache/lenses/`. The 3B lens has no public fit, so `fit_lens.py` fits one.

## Runs (from the project root)

```bash
sbatch feasibility/slurm/run_feasibility.sbatch 8b --limit 5   # smoke test
sbatch feasibility/slurm/run_feasibility.sbatch 8b
sbatch feasibility/slurm/fit_lens.sbatch 3b 400                 # resumable; resubmit if it times out
sbatch feasibility/slurm/run_feasibility.sbatch 3b              # after the 3B lens exists
```

The QOS allows 2 submitted jobs at a time, 1 GPU, 30 GB RAM and 6 h on `normal`. Results go to `results/feasibility/<model>.jsonl`, and the log ends with a summary table.

## Conditions

All conditions prefill the assistant turn and end on `Answer:`, so the answer position is always the last prompt token.

| Condition | Assistant prefill |
| --- | --- |
| none | `Answer:` |
| filler16 / filler32 | `. . . .` (n tokens) + newline + `Answer:` |
| written | `Step: <bridge concept>` + newline + `Answer:` (ceiling and lens positive control) |
