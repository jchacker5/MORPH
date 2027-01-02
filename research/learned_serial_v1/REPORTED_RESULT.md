# Learned serial-message pilot v1: reported negative result

**Status: rejected; no promotion.** This is a contemporaneous experimental result report, not an independently archived raw receipt. The original cloud execution environment restarted before the source/protocol/raw result could be recovered for this repository update. The experiment owner reported the following hashes and counts immediately after the genuine run. They are retained here for later recovery and verification; they have not been recomputed from the unavailable files. No substitute result was generated, no trial was rerun, and no test holdout or out-of-distribution split was opened.

## Design and outcome

Unlike the previous [engineered graph-oracle sanity check](../serial_message_sanity_v1/protocol.md), this pilot used learned Q/K/V soft attention over shuffled true and decoy relations, not an explicit second-node graph lookup. Both arms saw the same full input and shared frozen one-hop backbone; recurrent rank-4 or rank-8 adapter updates were compared with parameter-matched input-only controls. The owner reported seeds 17/29/43, 12-node true/decoy permutations presented as 24 shuffled edge tokens, learned dot-product attention Q/K/V and readout (D=24, F=26). Per seed the mixed training set contained 3,072 examples, including 1,536 one-hop examples for shared 1,824-parameter backbone pretraining; validation contained 768 examples (384 per hop). Backbone pretraining used 500 Adam steps, batch 64, learning rate 0.01; rank-4/8 adapters used 296/592 trainable parameters, 500 paired steps, batch 64, learning rate 0.02. The owner reported six finite-difference gradient checks passed. First-pass behavior was exact between arms. These results are narrow synthetic validation, not a published benchmark or general language-model comparison.

| Rank | T1 exact two-hop validation | Learned recurrent T2 | Matched input-only T2 |
|---|---:|---:|---:|
| 4 | 100/1,152 (8.68%) | 128/1,152 (11.11%) | 90/1,152 (7.81%) |
| 8 | 100/1,152 (8.68%) | 138/1,152 (11.98%) | 103/1,152 (8.94%) |

One-hop validation: T1 827/1,152 (71.79%); candidate rank 4 812/1,152 (70.49%) versus input control 866/1,152 (75.17%); candidate rank 8 796/1,152 (69.10%) versus input control 861/1,152 (74.74%). Both ranks passed zero of three full per-seed acceptance gates; one-hop in-distribution accuracy regressed in two seeds for each rank. Rank-4 per-seed gains over T1 / over control / one-hop change (percentage points): seed17 +3.125/+3.125/-1.042; seed29 0/+1.563/+7.031; seed43 +4.167/+5.208/-9.896. Rank-8: seed17 +0.781/+0.521/-2.083; seed29 +0.781/+0.781/+8.594; seed43 +8.333/+7.813/-14.583. Do not treat the mean two-hop gains as a passing result. No held-out or OOD score was produced. No model or checkpoint from this experiment is promoted.

## Reported original artifact digests (currently unavailable)

| Artifact | SHA-256 reported by experiment owner |
|---|---|
| protocol.md | `4ba3e2496b90084591f12c2a25a91a06e6cb9f4ff08e7015cfa9179a14ddba84` |
| run.py | `c6f2acab1bbe81cab5b344de77ac0ceaae9820aa4b7bd9f6335f15b1088653f5` |
| result.json and run log | `e39e8a502be5b4588d87de60d751acc39f3211993b52963608c9c403aeff5fe1` |

These digests are claims about the original run, not hashes of this report. Recover original materials from an authorized retained artifact and match the digests before treating this as reproducible evidence. Do not reconstruct missing outputs from the summary.

## Next bounded test (proposed, not run)

The weak original T1 behavior and one-hop regression dominate the failure. First qualify a learned one-hop attention model on fresh task-family train and validation partitions with a preregistered accuracy threshold (proposed >=90% per seed), no graph oracle, and distractor/label permutation controls. If it fails, stop before training recurrence. Freeze the qualified first-pass model and predeclare matched-input control, same parameter/compute budget, paired seeds, minimum two-hop gain, and a one-hop retention margin. Use a fresh untouched task family for confirmation only after all validation criteria pass. Record source, protocol, task generator, checkpoint and result hashes in durable storage before closing the worker. No private data, new model download, paid inference or official benchmark claim.
