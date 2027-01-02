# Research backlog: looped models and reproducible evaluation (v1)

Status: preregistration and evidence ledger, not a claim of frontier-model parity.
The current repository baseline is [47f59af3](https://github.com/jchacker5/MORPH/commit/47f59af34f9c2dc246a7f12383d9ad9c1f525796).
This extends, rather than replaces, the [original protocol](proposal.md) and
archived [autoresearch discovery trials](../results/lm/search/).

## Inspiration, not reproduced architecture

- [Thinking Machines Lab: Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)
  (November 20, 2026): the release reports middle-layer recurrence, sparse
  experts, native low-bit weights and variable-loop experiments. It does not
  establish that any of these mechanisms improve MORPH.
- [SpaceX Super Intelligence: Grok 5](https://spacexsi.com/news/grok-5)
  (December 31, 2026): the beta announcement reports independent benchmark
  comparisons and extended engineering workflows. We take the experimental
  discipline as inspiration, not its weights, private benchmarks or internals.

## Evidence checkpoint

The public [capstone record](../results/lm_followup/capstone.json) identifies
117,793 parameters and the original checkpoint SHA-256
`f5427a265db93ae777e7fcffc1e748552174ca205b92a9fa0a62c1b526eeff03`
(see the actual record for the authoritative checksum). Subsequent experiments
below are separately reported small-model measurements; prior raw reproducibility artifacts for alpha, progressive and prefix-router
trials are not included here. The rank-2 gate pilot retains its actual result
and reproduction requirements below. BPB is bits per byte
(lower is better); the two test corpora are not official frontier benchmarks.

| Experiment | Matched comparison and result | Disposition |
|---|---|---|
| Recurrent gate, alpha 0.1 | Three-seed validation T1 control 2.43456 vs candidate 2.44583 BPB; reported deeper gain 1.744 BPB. Sealed internal 2,323 windows / 111,504 bytes: T1 2.7399366 vs 2.7391842, deeper gain 1.690934. External 1,828 windows / 87,744 bytes: T1 2.437081 vs 2.443013, deeper gain 1.635867. | All halted at T1; no realized useful extra pass. Mechanism evidence only, not release. |
| Progressive depth | Control T1–T4 2.425868 / 2.893980 / 3.144842 / 3.364814 BPB; candidate 2.438105 / 2.665011 / 2.892293 / 3.113660. | Rejected: T2 worse than T1; T1 also worse than control. |
| Prior-loop message gate (rank 2) | [Actual result](../research/prior_message_gate_v1/result.json) and [method](../research/prior_message_gate_v1/README.md): 3 paired seeds, 192 validation windows × 48 bytes per seed. First-pass bitwise parity, T1 2.486447889; T2 prior-message 2.484451170 vs matched prelude-only 2.479227412 BPB. | Rejected: missed both improvement margins and one seed regressed. No held-out score, no promotion. |
| Prefix router | 97 parameters; 2,048 training windows per seed; 3 × 192 validation windows. Routed 0/576, gain 0, depth 1. | Rejected; no held-out test opened. |

Reported official Inkling Mini matrix coverage inventory: 65 displayed rows,
71 distinct conditions, **0 verified comparable official MORPH results**;
three internal conditions unavailable. This is coverage, not zero accuracy.
Do not substitute a similarly named task, a self-scored toy task or another
harness for a missing official score.

## Ten ordered experiments

| Rank | Hypothesis and next bounded experiment | Evidence required before promotion |
|---|---|---|
| 1 | Repeat only middle layers; compare one-pass and forced T2–T4 with tied weights. | Same split, seed, parameter count and calibrated compute; deeper pass must beat T1. |
| 2 | Zero-initialized recurrent residual gate on frozen backbone, without changing the single-pass path. **Tested and rejected**. | [Protocol](../research/prior_message_gate_v1/protocol.json): preserve T1 exactly; candidate T2 must beat T1 and parameter-matched control. Result failed improvement criteria; retain baseline. |
| 3 | Variable-depth curriculum, contingent on ranks 1–2. | Improvement at a real extra pass and compute-matched comparison; no forced depth claim. |
| 4 | Sparse experts with controlled pruning and healing. | Matched active and total parameters, routing utilization, held-out loss and latency; retain dense control. |
| 5 | Quantization-aware precision experiment. | BF16 or applicable float baseline, exact bit widths, measured bytes and error/latency on same hardware. |
| 6 | Provenance-tracked fixture and data pipeline. | Licensing, hashes, deduplication, frozen held-out split; no private records or benchmark leakage. |
| 7 | Verifiable reward learning on tasks with deterministic validators. | Frozen validator, reward-hacking checks, baseline without reward learning; independently score held-out. |
| 8 | Unified resumable rollout and scoring. | Versioned conditions, exact run receipt, resume idempotence, explicit unavailable vs unrun vs scored. |
| 9 | Retrieval, tools and memory as distinct ablations. | Same tasks, tool budget and corpus; distinguish retrieval from weight updates and prevent cross-fixture leakage. |
| 10 | Efficiency and independent safety review. | Measured end-to-end latency, peak memory, compute/token and quality trade-offs; independent review and regression suite. |

Rank 2 failed its predeclared gate. It preserved the frozen model and one-pass
path exactly but the additional message pass did not meet either minimum
improvement threshold. Do not promote this model or retune repeatedly on the
same validation set. A distinct next hypothesis is a zero-initialized low-rank
message transform on serial-reasoning tasks, with a matched input-only control,
fresh preregistered train/validation/holdout task families, and independently
confirmed gains. This remains proposed; ranks 1 and 3–10 remain unpromoted.

## Registry and reporting

The adjacent [machine-readable registry](research_backlog_v1.json) is the
versioned queue. Rows explicitly distinguish tested-and-rejected from proposed experiments;
a new result must carry exact source/checkpoint hashes, seeds, split
denominators, harness version, device, memory/time/compute, and comparison
conditions. Report negative results and uncertainty. Never convert reported
source claims into measured MORPH scores, and do not add weights, private
data or API calls to this ledger. No changes to existing training defaults.

For expanded primary-source context and the separate engineered graph-message sanity check, see the [research report](research_report_2027_01_02.md). The sanity check does not change the rejected gate disposition.

A subsequent genuine learned-attention serial pilot was also rejected (0/3 full per-seed gates for either rank; no held-out/OOD result). See the [reported result and unrecovered artifact digests](../research/learned_serial_v1/REPORTED_RESULT.md). This is a reported measurement, not raw evidence validated after the worker refresh. The next proposed action is to qualify first-pass one-hop accuracy on fresh tasks before testing recurrence.

The proposed first-pass qualification subsequently passed on 2,304/2,304 synthetic validation cases; learned soft-state two-hop composition passed all seed/rank validation and fresh held-out gates (1,152/1,152 per rank). Zero-adapter recurrent matched 100%, so no additional gain from low-rank readout training. Known hop depth selects final pass; no OOD or benchmark comparison. See [one-hop receipt](../research/onehop_backbone_v1/result.json), [two-hop receipt](../research/learned_soft_state_twohop_v1/result.json), and [research report](research_report_2027_01_02.md). Negative results remain preserved; no model promotion. Next: learned stopping without supplied target depth, using observable goal semantics and genuinely new graph structures. The frozen zero-adapter [3–7-hop length validation](../research/length_generalization_v1/result.json) subsequently passed 5,760/5,760 fresh synthetic cases and 3,389/3,389 no-revisit paths; all 15 preregistered seed/depth gates passed. Same 12-node graph class, supplied depth, no reserve holdout, no official benchmark or model promotion.
