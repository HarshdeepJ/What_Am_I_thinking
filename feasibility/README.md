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

## Following the 8B's J-space

Steer the 3B toward the 8B's lens readout at inference (`follow_8b.py`), and train it to follow that readout with LoRA (`jdistill.py`). Results are summarised in the pilot summary doc.

```bash
# SOCRATES (Yang et al. 2024) is not in the repo; fetch it once on the login node:
mkdir -p data/external && curl -L -o data/external/SOCRATES_v1.csv \
  https://raw.githubusercontent.com/google-deepmind/latent-multi-hop-reasoning/main/datasets/SOCRATES_v1.csv

cd feasibility && python items_known.py && cd ..            # well-known-facts riddles -> data/items_known.json
sbatch feasibility/slurm/check_known.sbatch                  # which hops each model knows -> results/known/
sbatch feasibility/slurm/hop_filter.sbatch                   # same for SOCRATES -> results/hop_filter/
sbatch feasibility/slurm/follow_8b.sbatch                    # jlens riddles, all conditions
sbatch feasibility/slurm/follow_8b.sbatch --items known --conds kl_8b kl_8b_noans kl_shuffled --strengths 0.02 --tag _known
sbatch feasibility/slurm/jdistill.sbatch --data known --teacher_correct --tag _known
```

Results go to `results/follow_8b/`, `results/jdistill/` (LoRA weights are gitignored) and `results/known/`.
