# What Am I Thinking

Pilot study: can extra tokens close the gap between Llama 3.2 3B and Llama 3.1 8B Instruct on multi-step riddles, and what role does the J-space (the representations readable with Anthropic's [Jacobian lens](https://github.com/anthropics/jacobian-lens)) play?

- Problem statement and codebase design: the two `.md` files in this folder.
- Pilot code: `feasibility/` (setup and job commands in [feasibility/README.md](feasibility/README.md)).
- Riddle sets: `data/`. Results and plots: `results/`. The thinking maps in `results/slices/*/*.html` are self-contained pages that open in a browser.
- The Jacobian lens code is a git submodule in `third_party/jacobian-lens`; clone with `--recurse-submodules`.

Lens files and model weights are not in the repo. The 8B lens comes from `neuronpedia/jacobian-lens` on Hugging Face; the 3B lens is fitted with `feasibility/fit_lens.py`.
