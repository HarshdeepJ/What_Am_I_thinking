# Problem Statement: Can Extra Tokens Close a Model-Size Gap? (Llama 3B vs 8B, J-lens)

2026-09-22 · @Someone

## Plain-language summary

We test whether a smaller AI model (Llama 3B) can match a bigger one (Llama 8B) on multi-step puzzles if we give it extra room before it answers. We also check why it works, by peeking at and editing its internal "mental whiteboard" (the J-space).

**The puzzles.** Chain riddles such as "the capital of the country shaped like a boot." To answer, the model must silently think "Italy" before "Rome." Italy is the in-between step: never said, but needed.

**The extra room.** Before the answer we give the model one of three things:

- **Written steps:** it writes "Italy" first, like scrap paper.
- **Filler:** meaningless tokens such as ". . . .", which add thinking time but no content.
- **Plan hint:** a line like "First find the country, then its capital," with no answers.

**Peeking.** The J-lens shows which words sit on the model's whiteboard. We check whether "Italy" appears, and whether the small model's whiteboard starts to look like the big one's.

**Poking.** We erase "Italy" from the whiteboard right before the answer. If the extra room stops helping once Italy is erased, the benefit depended on that thought. A fake erase of something irrelevant serves as the comparison.

**Keeping it honest.** Separate piles of puzzles for practice, tuning and final results. All settings written down before the final runs. Tools tested on easy cases before we trust them.

**What we will not claim.** Anything about consciousness, or that size alone causes the differences.

## Central question and research questions

**Central question:** Can extra tokens close a model-size performance gap on multi-step problems, and what causal role do J-lens-visible intermediates play when they do?

- **RQ1 (scale).** At zero written steps, how do Llama 3.2 3B and Llama 3.1 8B differ in accuracy? How many written steps does each need?
- **RQ2 (substitution).** Which types and amounts of extra tokens let the 3B model match the 8B model's zero-step accuracy? Do the same tokens also help the 8B model?
- **RQ3 (mechanism).** When extra tokens help, does the gain depend causally on the correct intermediates being represented in the J-space?

"Faster" in this project means fewer written tokens, not fewer layers or less compute.

## Background and contribution

The J-space is a small set of verbalizable internal representations, found with the Jacobian lens (J-lens). Unwritten intermediate steps appear there, and swapping them redirects answers ([Gurnee et al., 2026](https://transformer-circuits.pub/2026/workspace/index.html); [Anthropic summary](https://www.anthropic.com/research/global-workspace)).

- **Written steps can stand in for the J-space.** When the J-space was ablated, math problems solved with written reasoning held up better than the same problems answered directly.
- **Bigger models used silent steps more reliably.** Two-step swaps redirected answers in 54% of trials for Haiku 4.5 and 70% for Sonnet 4.5 and Opus 4.5.
- **Filler tokens can help frontier models.** Many of 13 frontier models gained up to 13 points from semantically irrelevant filler; the gain depended on the filler used ([Baherwani, Goldstein & Panda, 2026](https://arxiv.org/abs/2607.22925)).
- **Filler tokens can help small open models.** In 1.7B–32B models, inference-only filler placed right before "Answer:" worked best, and smaller models gained most ([Expanding Computation Spaces of LLMs at Inference Time](https://arxiv.org/abs/2509.24884)).

**Contribution.** Whether extra tokens help is partly known. This study adds a controlled within-family size comparison, plus a causal test of whether J-lens-visible intermediates drive any gain.

The code is Anthropic's reference implementation, [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens).

## Models and setup

The pair is Llama 3.2 3B Instruct (small) and Llama 3.1 8B Instruct (large), both non-reasoning models, run in bf16 on one NVIDIA A40 (46 GB).

| Role | Model | Why |
| --- | --- | --- |
| m\_small | Llama 3.2 3B Instruct | Same tokenizer as the 8B; fits easily |
| m\_large | Llama 3.1 8B Instruct | Largest same-family model that fits for lens fitting |

- **Shared tokenizer.** Both use the Llama 3 tokenizer, so J-lens readouts are lists of the same words and can be compared directly.
- **Numbers.** As far as known, numbers up to 999 are single tokens, so arithmetic chains are possible. Verify before building items.
- **Relationship.** Llama 3.2 3B was reportedly built partly from larger Llama 3.1 models. Verify; it means size is not the only difference.
- **Software.** PyTorch + transformers for every stage, with Anthropic's jacobian-lens code. Accept the Llama license on Hugging Face and set `HF_HOME` to a large disk.
- **Lenses.** Check Neuronpedia and Hugging Face for pre-fitted lenses first. Otherwise fit both on the A40; about 100 fitting prompts reportedly gives a usable lens (the paper used 1,000 × 128 tokens).
- **Jobs.** Run lens fitting and full runs as scheduler batch jobs on the cluster.

**Selection rule.** The pair is kept only if both models reach ≥ 0.8 accuracy on 2- and 3-hop items with all steps written, and both lenses pass basic quality checks. The size of the accuracy gap is not a selection criterion.

**Deferred.** Gemma 3 4B as an optional replication model, used only for within-model tests (different tokenizer).

## Problems

Each item is a k-hop chain x → z₁ → … → z\_{k−1} → y: x is in the prompt, the intermediates zᵢ are never stated, y is the answer. The main set uses k = 2 and 3; k = 1 items are controls.

**Task families (at least two):**

- Relational chains, e.g. "country shaped like a boot" → Italy → Rome.
- Arithmetic chains, e.g. ((a + b) × c) + d, with every value a single token.

**Item checks (all automatic):**

| Check | Rule |
| --- | --- |
| C1 Single token | Each zᵢ and y is one token in its natural surface form |
| C2 No leakage | No zᵢ appears in the prompt or matches y or its obvious variants |
| C3 Hop competence | Both models answer each single hop correctly when asked alone; failures dropped for both |
| C4 Shortcut reduction | Novel combinations of known facts; lowers but cannot rule out memorized shortcuts |
| C5 Swap partner | An alternative zᵢ′ in the same category gives a different single-token answer y′ |
| C6 Absent control | At least one same-category concept not on the chain, for calibration and shams |

**Variants and templates.** Each target has a fixed set of surface variants (e.g. " Rome", "Rome"). Each task family uses at least 3 prompt templates.

**Splits (fixed before any analysis, no overlap):**

| Split | Used for |
| --- | --- |
| P, pilot | Eligibility, filler choice, power estimates |
| V, validation | Behavioral screen, choosing conditions, calibration, intervention tuning |
| T₁, test-behavior | Confirmatory behavioral results |
| T₂, test-mechanism | Confirmatory mechanistic results |

Target size: at least 200 items per (task family, k) in each test split, adjusted by the power analysis.

## Conditions

Both models get every condition, so "the gap closed" can be told apart from "both models improved."

**Written budget b** (0 to k−1 steps written before the answer):

- Generated (primary): the model writes the first b intermediates in a fixed format. Accuracy is reported on all trials and on trials whose written steps are correct.
- Prefilled (secondary): the correct intermediates are supplied.

**Extra tokens n** ∈ {0, 4, 8, 16, 32, 64}, inserted in the assistant turn right before the answer cue:

| Type | What is inserted |
| --- | --- |
| Filler | One primary filler token, chosen in the pilot from types the literature found effective; other fillers exploratory |
| Scaffold | Fixed text naming each step's type ("First find the country, then its capital"), padded with filler to exactly n; budgets shorter than the text are not applicable |

Written-step conditions are kept out of the mechanism tests, because intermediates there can be copied from the page.

## Measurements

### Behavior

- **Correct:** the greedy top-1 token after the answer cue is in y's variant set.
- **Accuracy:** Acc(model, k, condition).
- **Written cost:** C(model, k) = the smallest b with accuracy ≥ τ.

### Readout (peeking)

- **Matched depth grid G.** About 10 relative depths spanning both workspace bands, mapped to each model's nearest layer, so both models get the same number of looks.
- **Search set.** Primary: all inserted positions plus the answer position. Secondary: the answer position alone.
- **Calibrated detection.** A word counts as present only if it beats same-category absent concepts (C6) run through the identical search, at a 5% false-positive rate per model and condition.
- **Trajectory (primary for RQ3).** Each (position, depth) cell gets its own absent-concept threshold. A word is detected at a position if it passes in at least 2 depths. Report first appearance and persistence, descriptively.
- **Logit lens.** Same measures with the logit lens; disagreements are reported as diagnostics, not as proof of artifact.
- **Nulls.** "Not detected at the examined locations," never "not computed."

### Readout similarity (secondary)

This asks whether extra tokens make the 3B whiteboard look more like the 8B whiteboard. The shared tokenizer makes the two readouts directly comparable.

- **Measures:** top-25 overlap (main), rank correlation and Jensen–Shannon distance (checks).
- **Layer pairing:** matched relative depth (main); layers paired by representational similarity on ordinary text (check).
- **Comparisons:** 3B with n tokens vs 8B with none; 3B with n vs 8B with the same n.
- **Answer excluded:** remove y and its variants, skip the final motor layers, and compare within correct trials, so similarity does not simply track accuracy.
- **Scaling:** floor = 3B vs 8B on unrelated puzzles; ceiling = 8B vs itself with a reworded prompt. Report (S − floor) / (ceiling − floor).
- **Two versions:** whole readout, and task-focused (intermediates and their categories only).

### Interventions (poking)

All layers, positions and strengths are fixed on the validation split.

- **Primary crossed test.** At the answer position, over fixed layers: disrupt = project out zᵢ's lens coordinate. Sham = project out a random direction with the same actual perturbation size. Specificity sham = project out the absent concept.
- **Localization (secondary).** The same at inserted positions only, with shams matched on the number of positions and perturbation size.
- **Swap.** Exchange zᵢ for zᵢ′ with the paper's lens-coordinate swap; success = answer becomes y′.
- **Rescue.** On failed trials, add the correct zᵢ's J-lens vector; success = answer becomes y.
- **Positive controls.** Every method must work on easy cases (k = 1 items, intermediates written in the prompt) before its results count.

## Hypotheses

### Primary (confirmatory)

**H1, scale gap.** For k = 2 and 3, Acc(8B, b = 0) − Acc(3B, b = 0) > 0, supported if the lower confidence bound is above 0. Claiming "no gap" needs an equivalence test with a margin ε fixed in advance.

**H3, substitution**, per token type:

- **H3a, reaches the baseline:** 3B with n extra tokens vs 8B with none. Supported if the lower 95% bound of the difference is above −δ (δ = 0.05).
- **H3b, gap at equal resources:** 3B with n extra tokens vs 8B with the same n.

**H6, causal dependence at the answer position.** Δ is the token benefit lost under disruption:

```latex
\Delta = [A_{\text{extra,sham}} - A_{\text{none,sham}}] - [A_{\text{extra,disrupt}} - A_{\text{none,disrupt}}]
```

Estimated on all paired items in T₂, on the accuracy scale. Supported if the lower confidence bound of Δ is above 0. Specificity is tested directly: Δ(correct concept) − Δ(absent concept) > 0. This is called causal dependence, not formal mediation.

### Secondary (exploratory)

- **H2, written cost:** C(8B, k) ≤ C(3B, k).
- **H4, presence:** calibrated presence of correct intermediates at b = 0 is higher in the 8B.
- **H5, use:** swap success at b = 0 is higher in the 8B.
- **H7, convergence:** calibrated presence in the 3B rises with n.
- **H8, readout similarity:** scaled 3B-to-8B similarity (answer excluded) rises with n, and items with higher similarity are more often correct.
- **Type ordering:** written > scaffold > filler, as a hypothesis, not an assumption.

### Diagnostic D1, rescue

Interpreted only when its positive control passes. High success: the downstream computation can succeed when the intermediate is supplied. Low success: inconclusive. Neither locates the original bottleneck on its own.

## Stages and gates

The work runs in four stages; conditions are chosen on the validation split and frozen before any test data is used.

```mermaid
flowchart LR
  S0["Stage 0: Pilot<br/>split P"] --> S1["Stage 1: Screen + tune<br/>split V"]
  S1 --> F{{"Freeze all settings"}}
  F --> S2["Stage 2: Behavior<br/>split T1"]
  F --> S3["Stage 3: Mechanism<br/>split T2"]
```

Both test stages start only after every setting is frozen.

| Stage | Split | Work | Gate |
| --- | --- | --- | --- |
| 0 Pilot | P | Eligibility incl. basic lens quality; tokenizer checks; filler and scaffold choice; memory check for fitting; effect sizes | Both models ≥ 0.8 with written steps; workspace band visible; written intermediates detectable |
| 1 Screen + tune | V | All behavioral conditions on both models; pick conditions with a gain; calibrate detection; intervention positive controls; fix parameters | Preregistration written and frozen |
| 2 Behavior | T₁ | All conditions, selected or not, on both models; H1, H2, H3 | None |
| 3 Mechanism | T₂ | Frozen conditions only; H4–H8, trajectories, localization, rescue | Methods that failed positive controls excluded from claims |

## Analysis plan

The item is the unit of analysis, and every uncertainty estimate respects that.

- **Clustering.** Confidence intervals by item-level cluster bootstrap. Mixed-effects logistic models with random effects for item and template.
- **Paired design.** Both models see identical items, so comparisons are paired.
- **Accuracy-vs-n curves.** Reported with simultaneous 95% bands across all tested budgets.
- **Smallest certified budget.** Per token type, the smallest n whose lower non-inferiority bound exceeds −δ under the simultaneous bounds. No monotone effect is assumed, so "16 works, 64 doesn't" is captured. Budgets that fail are "not certified," not "inferior."
- **H6.** Δ on the accuracy scale from all paired items in T₂; a logistic model may be used via predicted probabilities.
- **Pooling.** The primary analysis pools task families and k = 2, 3. Per-family and per-k results are secondary and uncorrected.
- **Multiplicity.** Holm correction across the primary family: H1, H3a per token type, and H6 per frozen condition.
- **Power.** Items per cell set from pilot effect sizes; the H6 interaction usually needs more items than the main effects.

## Threats to validity

| Threat | Mitigation |
| --- | --- |
| Lens less faithful on one model | Quality gate; logit-lens diagnostics; nulls reported as non-detection |
| 8B has more layers, so more chances to detect | Matched depth grid; calibrated thresholds |
| More positions scanned, more false positives | Calibration with the identical search per condition |
| Intermediate computed early, gone by the answer | Trajectory analysis primary for RQ3 |
| Presence is not dependence | Crossed disrupt-vs-sham design at the answer position |
| Longer condition gets more interventions | Primary test at the answer position only; localization matched on positions and size |
| Intervention damages unrelated information | Random and absent-concept shams; positive controls |
| Choosing conditions on test data | Conditions chosen on V, frozen before T₁ and T₂ |
| Filler effect depends on the token | Primary filler fixed in Stage 0; others exploratory |
| Both models improve equally | H3a and H3b reported separately |
| Readout similarity just tracks accuracy | Answer removed, motor layers skipped, correct-vs-correct comparisons |
| Missing facts, not failed chaining | Hop competence (C3) for both models |
| Copying from written steps | Written conditions excluded from mechanism tests |
| 3B and 8B differ in more than size | Claims limited to "within this pair" |

## Parameters to fix in advance

Every value below is a proposed default, locked at the stage shown.

| Parameter | Default | Fixed at |
| --- | --- | --- |
| Model pair | Llama 3.2 3B / 3.1 8B Instruct, bf16 | Stage 0 |
| Accuracy threshold τ | 0.8 | Before Stage 0 |
| Hop counts | k = 2, 3; k = 1 control | Before Stage 0 |
| Extra-token budgets n | 0, 4, 8, 16, 32, 64 | Before Stage 0 |
| Primary filler token, scaffold texts | From the cited literature | Stage 0 |
| Lens fitting | Prompts, length, corpus; or pre-fitted | Stage 0 |
| Items per cell, templates | From power analysis; ≥ 3 templates | Stage 0 |
| Non-inferiority margin δ | 0.05 | Before Stage 1 |
| Stage 1 gain threshold | ≥ 5 points, CI excluding 0 | Before Stage 1 |
| Depth grid G | 10 relative depths | Stage 1 |
| Search positions | Inserted + answer (primary) | Stage 1 |
| False-positive rate | 5% | Before Stage 1 |
| Trajectory rule | Detected in ≥ 2 depths | Stage 1 |
| Similarity top-K, motor layers skipped | 25; from lens diagnostics | Stage 1 |
| Intervention layers, strengths | From validation | Stage 1 |

## Interpreting outcomes

Each result maps to a claim of matching strength; inconclusive results stay inconclusive.

| Outcome | What we can say |
| --- | --- |
| H1 not supported | A positive gap was not established; "no gap" needs the equivalence test |
| No gap, but tokens help either model | Mechanism questions still apply to that model's gain |
| H3a holds, H3b fails | 3B reaches the 8B baseline; the gap at equal resources remains |
| H3a and H3b hold | Tokens narrow the gap even when both models get them |
| H3 fails for all types | Extra tokens did not close the gap at the budgets tested |
| H6 supported, specificity holds | The token gain depends on the correct intermediate at the answer position |
| H6 not supported, methods validated | Dependence on the tested representation at the answer position was not established |
| Methods fail positive controls | Behavioral results stand; mechanism not testable with these tools |
| H7 or H8 hold without H6 | Intermediates become visible or readouts converge, but they are not shown to drive the gain |
| Localization effects only | Suggestive evidence of use at inserted positions; secondary |
| D1 high, control passed | Downstream computation can succeed when the intermediate is supplied |
| D1 low | Inconclusive |

## Scope, deliverables and open items

**Scope.** Results apply to this Llama pair, the chosen task families, single-token intermediates, and the locations examined. No claims about consciousness, multi-token concepts, or size as the sole cause.

**Deliverables:**

- Item set, generator code, all checks, and the four splits.
- Lenses used, with fitting settings.
- Preregistration of every parameter, written before Stage 2.
- Stage 2: accuracy curves over written and extra-token budgets for both models.
- Stage 1 and 3: lens-quality and intervention-validation report; trajectories; presence and similarity results; swap, rescue and crossed-intervention results.
- Final report mapped onto the outcomes table.

**Open items:**

- [ ] Accept the Llama license and log in on the cluster
- [ ] Verify tokenization of numbers and candidate intermediates
- [ ] Verify how Llama 3.2 3B relates to Llama 3.1 models
- [ ] Look for pre-fitted lenses for both models
- [ ] Pick the primary filler token from the cited papers
- [ ] Build the item generator with C1–C6 checks
- [ ] Run the Stage 0 pilot

Codebase design (HLD, LLD, UML): [Codebase design](file/50f28913-6104)
