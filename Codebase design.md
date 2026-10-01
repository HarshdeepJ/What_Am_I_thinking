# Codebase design: HLD, LLD and UML

## Overview and design principles

The codebase is one Python package, `jspace_tokens`, that turns a YAML config into items, model runs, stored records and statistics, one stage at a time. It runs on a single A40 through Slurm batch jobs.

**Design principles:**

- **Config-driven.** Every run is fully described by a config file; no settings hide in code.
- **Separation of concerns.** Items, models, lenses, conditions, interventions, runners, storage and analysis are separate modules with narrow interfaces.
- **Preregistration enforced in code.** A freeze guard refuses to touch the test splits until the frozen settings and their hash exist.
- **Reproducible by default.** Greedy decoding, fixed seeds, pinned library versions and a manifest per run.
- **Resumable.** Work is split into shards; a crashed job restarts where it stopped.
- **One model on the GPU at a time.** Both models never share the 46 GB, which keeps memory predictable.

**Terms.** HLD (high-level design) = the big components and how data flows between them. LLD (low-level design) = the classes, their methods and how they collaborate. UML = standard diagrams of those classes and calls.

## High-level design (HLD)

Ten components pass data one way: config → items → runs → records → statistics.

```mermaid
flowchart LR
  CFG["Config + Registry"] --> IF["Item Factory"]
  IF --> SPL["Split Manager"]
  SPL --> GRD{{"Freeze Guard"}}
  GRD --> RUN["Runners"]
  MR["Model Runtime"] --> RUN
  LS["Lens Service"] --> RUN
  CB["Condition Builder"] --> RUN
  RUN --> RS[("Result Store")]
  RS --> AN["Analysis + Reports"]
```

The freeze guard sits between the item splits and the runners, so no runner reaches T₁ or T₂ early.

| Component | Responsibility | Main inputs → outputs |
| --- | --- | --- |
| Config + Registry | Load YAML, validate, map names to classes | YAML → typed config objects |
| Item Factory | Generate chain puzzles; run checks C1–C6 | Fact tables, tokenizers → validated items |
| Split Manager | Assign P, V, T₁, T₂; hash each split | Items → frozen split files |
| Freeze Guard | Block test splits until preregistration is frozen | Manifest hash → allow or refuse |
| Model Runtime | Load one model in bf16; forward passes with hooks | Token ids → logits, hidden states |
| Lens Service | Fit or load J-lenses; readouts; token vectors | Hidden states → ranked words |
| Condition Builder | Build prompts for written, filler and scaffold conditions | Item + condition → token ids, answer position |
| Runners | Execute behavior, readout, similarity and intervention runs | Items × conditions → records |
| Result Store | Write and read records with run manifests | Records → Parquet files |
| Analysis + Reports | Bootstrap CIs, non-inferiority, Δ, Holm; figures | Records → tables, plots |

**Data flow by stage:**

| Stage | Split | Runners used | Output |
| --- | --- | --- | --- |
| 0 Pilot | P | Behavior, Readout (quality checks) | Eligibility report, filler choice |
| 1 Screen + tune | V | Behavior, Readout, Intervention (positive controls) | Frozen preregistration manifest |
| 2 Behavior | T₁ | Behavior | H1–H3 records |
| 3 Mechanism | T₂ | Readout, Similarity, Intervention | H4–H8, Δ records |

## Repository layout

One folder per component, mirroring the HLD, so each module has a single owner and purpose.

```
jspace-tokens/
├── configs/
│   ├── model/        llama32_3b.yaml, llama31_8b.yaml
│   ├── task/         relational.yaml, arithmetic.yaml
│   ├── condition/    written.yaml, filler.yaml, scaffold.yaml
│   └── stage/        stage0.yaml … stage3.yaml
├── prereg/           frozen manifest.yaml + manifest.sha256
├── data/
│   ├── facts/        source fact tables for relational chains
│   └── items/        P.parquet, V.parquet, T1.parquet, T2.parquet
├── lenses/           fitted or downloaded lens files per model
├── results/<run_id>/ records/*.parquet, manifest.json, logs/
├── src/jspace_tokens/
│   ├── config.py         typed config + registry
│   ├── items/            schema.py, generators.py, validators.py, splits.py
│   ├── models/           adapter.py, hooks.py
│   ├── lens/             adapter.py, calibration.py, similarity.py
│   ├── conditions/       condition.py, prompt_builder.py
│   ├── interventions/    base.py, project_out.py, sham.py, swap.py, inject.py
│   ├── runners/          base.py, behavior.py, readout.py, similarity.py, intervention.py
│   ├── storage/          result_store.py, manifest.py
│   ├── guards/           freeze.py
│   ├── analysis/         bootstrap.py, noninferiority.py, delta.py, multiplicity.py
│   └── cli.py            `jst run --stage 1 --model llama32_3b`
├── jobs/slurm/       fit_lens.sbatch, run_stage.sbatch
├── tests/
│   ├── unit/
│   └── integration/
├── notebooks/        exploration only; never used for confirmatory results
└── pyproject.toml    pinned versions (torch, transformers, jlens)
```

## Low-level design (LLD)

Each component is a small set of classes behind an interface, so any part (a generator, an intervention, a model) can be swapped without touching the others.

| Class | Module | Key methods | Notes |
| --- | --- | --- | --- |
| `Item` | items/schema | — | Frozen dataclass: id, family, k, prompt slots, intermediates, answer, variants, swap partner, absent controls, template id, split |
| `ItemGenerator` (abstract) | items/generators | `generate(n) → list[Item]` | Subclasses: `RelationalChainGenerator`, `ArithmeticChainGenerator` |
| `ItemValidator` | items/validators | `check(item) → Report` | Runs C1–C6; uses tokenizer and `HopCompetenceChecker` |
| `SplitManager` | items/splits | `assign()`, `freeze() → hash` | Deterministic split by seeded hash of item id |
| `FreezeGuard` | guards/freeze | `require(split)` | Raises unless the prereg manifest exists and its hash matches |
| `ModelAdapter` | models/adapter | `forward(ids, hooks)`, `answer(ids)`, `n_layers` | Wraps a transformers model in bf16; one at a time on GPU |
| `HookManager` | models/hooks | context manager | Registers and always removes read/write hooks |
| `JLensAdapter` | lens/adapter | `fit()`, `load()`, `readout(h, layer)`, `vector(tok, layer)` | Thin wrapper over the jlens library |
| `DetectionCalibrator` | lens/calibration | `threshold(model, condition)` | Absent-concept false-positive calibration |
| `SimilarityScorer` | lens/similarity | `score(r_small, r_large)` | Top-25 overlap, rank correlation, JS distance; floor/ceiling scaling |
| `Condition` | conditions/condition | — | Dataclass: type (none, written\_gen, written\_pre, filler, scaffold), budget |
| `PromptBuilder` | conditions/prompt\_builder | `build(item, cond) → Prompt` | Returns token ids and the answer position t\* |
| `Intervention` (abstract) | interventions/base | `apply(h, layer, pos)` | Subclasses: `ProjectOut`, `NormMatchedSham`, `LensSwap`, `Inject` |
| `BaseRunner` (abstract) | runners/base | `run()`, `process(item, cond)` | Loops, shards, resumes, writes records |
| `ResultStore` | storage/result\_store | `write(records)`, `read(query)` | Parquet per shard plus a run manifest |

**Design patterns used:**

- **Strategy:** interventions and item generators are interchangeable behind one interface.
- **Template Method:** `BaseRunner.run()` fixes the loop (shard, resume, write); subclasses fill in `process()`.
- **Registry + Factory:** config names such as `intervention: project_out` map to classes.
- **Repository:** `ResultStore` hides file formats from runners and analysis.
- **Guard:** `FreezeGuard` enforces the preregistration rule at one choke point.
- **Context manager:** `HookManager` guarantees hooks are removed even when a run fails.

## UML diagrams

### Class diagram

The core classes and how they relate; hollow arrows are inheritance, plain arrows are "uses."

```mermaid
classDiagram
  class Item {
    +str id
    +int k
    +list intermediates
    +str answer
    +str split
  }
  class ItemGenerator {
    <<abstract>>
    +generate(n) list~Item~
  }
  class ItemValidator {
    +check(item) Report
  }
  class SplitManager {
    +assign()
    +freeze() str
  }
  class FreezeGuard {
    +require(split)
  }
  class ModelAdapter {
    +forward(ids, hooks)
    +answer(ids)
  }
  class JLensAdapter {
    +readout(h, layer)
    +vector(tok, layer)
  }
  class Condition {
    +str type
    +int budget
  }
  class PromptBuilder {
    +build(item, cond) Prompt
  }
  class Intervention {
    <<abstract>>
    +apply(h, layer, pos)
  }
  class ProjectOut
  class LensSwap
  class BaseRunner {
    <<abstract>>
    +run()
    +process(item, cond)
  }
  class InterventionRunner
  class ResultStore {
    +write(records)
    +read(query)
  }
  ItemGenerator ..> Item : creates
  ItemValidator ..> Item : checks
  SplitManager --> Item
  Intervention <|-- ProjectOut
  Intervention <|-- LensSwap
  BaseRunner <|-- InterventionRunner
  BaseRunner --> FreezeGuard
  BaseRunner --> ModelAdapter
  BaseRunner --> PromptBuilder
  BaseRunner --> ResultStore
  PromptBuilder --> Condition
  InterventionRunner --> Intervention
  Intervention --> JLensAdapter
```

Other subclasses (`BehaviorRunner`, `ReadoutRunner`, `SimilarityRunner`, `NormMatchedSham`, `Inject`, `ArithmeticChainGenerator`) follow the same pattern and are listed in the LLD table.

### Sequence diagram: one crossed-intervention trial

One item under one condition (tokens on or off) and one intervention (disrupt or sham), at the answer position.

```mermaid
sequenceDiagram
  participant R as InterventionRunner
  participant G as FreezeGuard
  participant P as PromptBuilder
  participant M as ModelAdapter
  participant I as ProjectOut / Sham
  participant L as JLensAdapter
  participant S as ResultStore
  R->>G: require(T2)
  G-->>R: ok (manifest hash matches)
  R->>P: build(item, condition)
  P-->>R: token ids, answer position t*
  R->>M: forward(ids, hooks at t*, layers)
  M->>I: apply(h, layer, t*)
  I->>L: vector(z_i, layer)
  L-->>I: J-lens direction
  I-->>M: edited h
  M-->>R: answer logits
  R->>S: write(correct, logprob, condition, intervention)
```

The runner repeats this for tokens on/off × disrupt/sham/absent-sham, so Δ can be computed per item.

## Data schemas and storage

All records are long-format Parquet, one row per observation, keyed by `run_id` + `item_id` so any analysis can join them.

| Table | One row per | Key columns |
| --- | --- | --- |
| `items` | Puzzle | item\_id, family, k, template\_id, split, intermediates, answer, variants, swap\_partner, absent\_controls |
| `behavior` | Item × model × condition | run\_id, item\_id, model, cond\_type, n, b, predicted\_token, correct, answer\_logprob, written\_steps\_correct |
| `readout` | Item × model × condition × position × depth × target | run\_id, item\_id, model, position\_idx, rel\_depth, layer, target\_token, target\_role (intermediate / absent), rank |
| `similarity` | Item × condition × depth | run\_id, item\_id, n, rel\_depth, overlap\_top25, spearman, js\_distance, scaled\_score, version (whole / task) |
| `intervention` | Item × model × condition × intervention | run\_id, item\_id, model, tokens\_on, kind (disrupt / sham / absent\_sham / swap / inject), location, layers, perturb\_norm, correct, new\_answer |
| `manifest` | Run | run\_id, stage, split, config\_hash, prereg\_hash, git\_commit, lib\_versions, seed, start/end time |

- **Run ids** are a hash of config + split + model, so rerunning the same thing overwrites the same place, and anything new gets a new id.
- **Readout storage** keeps only target words (intermediates, answer, absent controls) plus top-25 lists, not full vocabulary scores, to keep files small.
- **Lens files** are stored once per model and referenced by hash in the manifest.

## Reproducibility, cluster jobs and testing

The non-functional requirements are reproducibility, resumability and fitting in 46 GB; each has a concrete mechanism.

| Requirement | Mechanism |
| --- | --- |
| Same result on rerun | Greedy decoding; fixed seeds; pinned versions in `pyproject.toml`; deterministic splits |
| Traceable results | Manifest per run with config hash, prereg hash, git commit and library versions |
| Preregistration respected | `FreezeGuard` blocks T₁/T₂; prereg manifest is committed and hashed before Stage 2 |
| Survives job crashes | Items split into shards; completed shards skipped on restart |
| Fits in 46 GB | One model per job, bf16, tunable batch size; lens fitting as its own job |
| No leaking hooks | All hooks through `HookManager` context manager |

**Cluster jobs (Slurm):**

- `fit_lens.sbatch MODEL`: fit or download the lens for one model; writes to `lenses/`.
- `run_stage.sbatch STAGE MODEL`: runs one stage for one model; array jobs over shards.
- `HF_HOME` and `results/` point to scratch or project storage, not home.

**Testing:**

- **Unit tests:** tokenizer checks (C1); projection math (project-out removes only the target coordinate); the norm-matched sham has the same perturbation size; `FreezeGuard` refuses without a manifest; split assignment is deterministic.
- **Integration test:** the whole pipeline end to end on a tiny model (e.g. GPT-2) and 20 items, run on every change.
- **Scientific positive controls:** swap on k = 1 items and injection of written intermediates must succeed on each Llama model; these run in Stage 1 and are stored like any other result.

**Suggested build order:** items + validators → model adapter + prompt builder → behavior runner (Stage 0/2 work) → lens adapter + readout runner → interventions → similarity → analysis.
