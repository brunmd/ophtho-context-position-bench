# Pre-specification: second local model (Qwen3.8-27B) on G-explicit

Written on 1 December 2026, 13:35 (UTC-3), before the run described below was started.
This file is committed and pushed before any call of that run is made. It is a time-stamped
pre-specification in a public repository, not a registration with a third-party registry.

## Question

In the first local model (Qwen3.6-35B-A3B), with the question placed at the start of the history,
accuracy on G-explicit rose with the depth of the decisive block (6 of 20 cases correct at 5%, 20 of
20 at 95%), and there was no order with the question at the end. Does the same pattern appear in a
second quantised local model of the same family?

## Data to be collected

- Model: `qwen3.8:27b` (Ollama digest `e345abb53bfe`, quantisation Q4_K_M), Ollama 0.40.18, same machine.
- Task: glaucoma task, G-explicit (generator `medico-v0.3`, `densidade="explicita"`), nominal length 32K tokens.
- Cases: seeds 1 to 20, five positions of the decisive block (5, 25, 50, 75, 95%), question at the
  start and at the end: 200 calls.
- Request settings: temperature 0, seed 0, reasoning off, at most 256 output tokens, `num_ctx` 51,200,
  `truncate: false`. One call per prompt.
- Truncation control on every call: prompt tokens reported by the runtime are compared with the
  count expected from the prompt length.
- Short-context control: the same block in a history of about 4K tokens, seeds 1 to 20, block in the
  middle, question at the end (20 calls), same settings.

## Exclusion

- A call flagged by the truncation control (processed tokens more than 10% below the expected count,
  or within 8 tokens of the context limit) is excluded. If that leaves a case without one of its five
  positions, the case is dropped from the paired tests, and this is reported.
- A call that ends in an HTTP error is repeated (the queue is idempotent). No other exclusion.

## Primary comparison

Question at the start. Within each case, the answer at 95% against the answer at 5%.
Test: exact two-sided sign test over the discordant cases (cases correct at 95% and wrong at 5%,
against cases wrong at 95% and correct at 5%).

## Secondary comparisons

Cochran's Q across the five positions with the case as block, p value by permutation of the positions
within each case (20,000 permutations, generator seed 0), computed separately for the question at the
start and for the question at the end.

## How the result will be worded

- The pattern is said to appear in the second model only if the primary comparison favours 95% with
  two-sided p < 0.05. In that case the paper will say that it appeared in two quantised local models
  of the same family.
- Otherwise the paper will say that the pattern was not found in the second model and is specific to
  the first model in this design.
- In neither case will the result be generalised to local models.
- Counts by position and placement, error types and the 4K control are reported descriptively,
  whatever they show.

## What had already been seen when this file was written

- An earlier, partial run of this model on G-explicit existed (34 calls: 33 with the question at the
  start and 1 with the question at the end, seeds 1 to 10, without `truncate: false`). It was stopped.
  Its rows are archived in `resultados/qwen38_explicita_parcial_antes_do_prereg.jsonl` and are not
  used in the analysis.
- The outcome of exactly one of those calls was displayed during the work session: the first
  completed call, with the question at the end, which was correct. Row counts of the partial run were
  displayed. No other outcome and no accuracy by position was displayed or inspected.
- The results of the first model (Qwen3.6-35B-A3B), including its replication, were known and are
  the reason for this run.

Because one outcome had been seen, the paper will describe this analysis as specified before the run
with that disclosure, not as blind.

## Deviations

Any deviation from this file will be listed in the paper.

## Amendment 1 (1 December 2026, 14:50 UTC-3), written before any outcome of this run was inspected

The author set 16:30 as the deadline for the paper. At the measured speed (81 to 103 s per call)
the 200 pre-specified calls cannot be completed in time. When this amendment was written, 41 calls
had been made and only their counts per cell had been looked at (30 of the 40 calls of the primary
comparison; 11 calls at 25, 50 and 75% with the question at the start; none with the question at
the end). No outcome and no accuracy had been displayed or inspected.

Changes:

1. The primary comparison is unchanged and is completed in full: question at the start, 95% against
   5% within case, seeds 1 to 20, exact two-sided sign test. The wording rule is unchanged.
2. The secondary analysis (Cochran's Q across five positions, for both question placements) is
   dropped, because the runs at 25, 50 and 75% and the full question-at-the-end arm cannot be
   completed. In its place, the same within-case comparison of 95% against 5% is run with the
   question at the end, on seeds 1 to 10 first and on seeds 11 to 20 if time allows. It is reported
   with the number of cases actually completed, as a secondary, descriptive comparison.
3. The 4K control is unchanged (20 seeds, block in the middle, question at the end).
4. The 11 calls already made at 25, 50 and 75% stay in the data file and are not analysed.
5. Calls still running at 16:00 are stopped. Cases without both positions are left out of the paired
   comparison, and the number of cases is reported.
