# Predictor r3 and gate G3 (phase 10, 27 November 2026)

**G3 passed. `r3_component` is selected and frozen** ([freeze marker](validation/model_freeze_marker.json): calibration `78328d22…7e5d`, commit `cf13e24`). Every rule comes from the [r3 specification](../../docs/predictor-v2/r3-specification.md), frozen at gate S1. The data are the [G2 v3 main campaign](../g2v3-campaign-20261127/README.md).

## 1. Data and isolation

**Derivation.** The profile and partition commands (`scripts/campaign/derive_g2v2_tables.py features`, `profiles --splits training validation`, `partitions`) ran from `git archive g2v3-freeze` (commit `0e7bcb7`), not the working tree. The reference verifier hashes every module under `src/`, and the r3 modules would change that hash.
- The campaign stored container paths (`/app/…`): the grid in the campaign plan and the dataset manifest in the run plans. [derive_wrapper.py](derivation/derive_wrapper.py) maps them onto the extract at runtime and runs the unchanged script. No file in the extract is modified.
- The workspace is a private directory (mode 700) on the workstation.
- The reference bundles came from the S3 mirror. Their index hashes match the [phase 8 record](../g2v3-phase8-setup-20261125/references/): short `c5f0d756…`, long `4f487c2d…`.

**Contract** ([aws_g2v3_dataset_contract.json](../../configs/predictor/aws_g2v3_dataset_contract.json)). It is r2's contract with the G2 v3 identifiers and int8 evidence, with one change: `max_probe_age_seconds` is 7,200, not 3,600.
- Validation sub-block `V02-L0-r0` was stopped by the 14 h watchdog 13 s after its pre-sub-block probe (26 Nov 22:03:21 UTC). It resumed at 23:44, so its attempts ran up to 6,089 s after that probe.
- Its post probe (59.55 Mb/s, 20.48 ms) matches the pre probe (59.56 Mb/s, 20.43 ms).
- The limit follows from the logged interruption and was set before any validation outcome was read. No other sub-block's attempts ran more than an hour after their probe.

**Partitions** ([partition_audit.json](derivation/partition_audit.json), [profiles_index.json](derivation/profiles_index.json)):

| Partition | Content | SHA-256 |
| --- | --- | --- |
| `training.jsonl` | 32,000 attempts: T01–T14, 172 sub-blocks, all `ok` | `41308f7d57743efd9b10fdd355b02929782bc1c9612fd6f28677554567e2f8c7` |
| `validation_inputs.jsonl` | 6,600 input snapshots, no outcomes | `2a4fbf5a2d4a25e635e29bf41c2ce4aa34aade1e19b451f8326e62e3bc1593d4` |
| `validation_targets.jsonl` | The validation outcomes, sealed at mode 000 until the single pass | `12e0e3f074ee132af72355d33a2ed353f216a2562d242e95cb06cfd815ae3119` |

- The 72 validation profile directories (`profiles/V*`) hold outcomes, so they were set to mode 000 right after partitioning.
- Evaluation (E01–E06, 6,600 attempts) was only counted from the run plans. It was never profiled or opened (`evaluation_profiles_opened: []`).

**Isolation record.** Before the single pass, no validation latency or outcome was printed or used:
- The phase 9 cell-winner look read the T sub-blocks only.
- To find the probe-age failure, a script parsed the V sub-blocks' journals and printed only sub-block IDs and the gaps between attempt start times and their probe times.
- For `V02-L0-r0`, the pre and post network probes and the sub-block's validity flag were read. Those are network measurements, not outcomes.

## 2. Pooling check (section 1)

**Failed, so r3 is fitted on G2 v3 training only** ([pooling_check.json](candidate/pooling_check.json)).
- There are 28 shared groups, and 23 are within 5% of the pilot.
- The five that fail are all short-task, two-crop:

| Group | G2 v3 | Pilot | Difference |
| --- | ---: | ---: | ---: |
| E `edge/full`, L0 | 627.0 | 583.4 | +7.5% |
| E `edge/full`, L1 | 959.3 | 884.5 | +8.5% |
| S `cloud/raw_image`, C0 | 147.0 | 138.2 | +6.4% |
| S int8 split, C0 | 99.9 | 92.0 | +8.5% |
| S bf16 split, C0 | 98.8 | 91.0 | +8.5% |

Values are medians of request-cell stage medians, in ms. Every multi-crop and long-task group is within 1.6%. The difference is confined to the two-crop requests, which are a different set of images and questions in each campaign.

## 3. Fit and training review (sections 4 and 6)

**Fit** ([calibrations](candidate/)):
- **Window:** W = 2,048 KiB, chosen from the search losses: 2,048, 4,096 KiB and ∞ all about 1.2, against 509 at 256 KiB and 4,077 at 64 KiB.
- **Network scales:** b_c = 1.002–1.011 for all four remote configurations, so the warm-window transfer term fits almost exactly.
- **Clamping:** none needed.
- **Request bytes:** the bf16 split is 2.99 MB, int8 1.49 MB and `bf16_zstd` 2.12–2.13 MB.

**Training review** ([training_review.json](candidate/training_review.json)): out-of-fold median / P90 APE in %.

| Model | Edge | Cloud | bf16 | `bf16_zstd` | int8 | Top-1 |
| --- | --- | --- | --- | --- | --- | ---: |
| `r3_component`, grouped 5-fold CV | 2.8 / 12.1 | 1.7 / 8.3 | 0.6 / 4.6 | 0.7 / 4.7 | 0.7 / 5.1 | 95.3% |
| `r3_component`, leave one condition out | 2.6 / 11.4 | 1.7 / 8.0 | 0.7 / 4.6 | 0.7 / 4.6 | 0.8 / 5.1 | 95.4% |
| `r3_additive`, grouped CV | 3.9 / 12.7 | 4.6 / 15.4 | 2.0 / 6.4 | 2.3 / 6.5 | 2.5 / 7.1 | 95.1% |
| `constant_median`, grouped CV | 14.6 / 68.2 | 46.2 / 261.5 | 31.4 / 110.8 | 29.7 / 112.4 | 29.4 / 118.0 | 68.6% |

**Candidate:** `r3_component`. Its worst grouped-CV P90 is 12.1%, below the 30% switch to the additive model. Its weakest breakdown is the cloud under tenant load Q: median 12.5%, P90 43.7%.

The candidate, its calibrations and the review were committed with the hashed predictions for all 3,300 validation units × 5 configurations × 3 models ([prediction_manifest.json](candidate/prediction_manifest.json), [validation_predictions.jsonl.gz](candidate/validation_predictions.jsonl.gz)). They were committed in `cf13e24` before the targets were unsealed.

The manifest names commit `5a750ac` with the r3 files untracked. Those files were committed unchanged in `cf13e24`.

## 4. Validation, single pass (sections 7 and 8)

The targets were unsealed at 16:47:01 UTC and matched their hash. The decision was written at 16:47:03 ([decision.json](validation/decision.json), [validation_report.json](validation/validation_report.json)).

**Median / P90 APE in %; the limits are 15 / 30:**

| Model | Edge | Cloud | bf16 | `bf16_zstd` | int8 | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| **`r3_component`** | 5.6 / 11.7 | 2.7 / 6.9 | 0.6 / 3.9 | 0.6 / 3.8 | 0.7 / 4.1 | **pass** |
| `r3_additive` | 5.0 / 13.0 | 4.6 / 12.1 | 2.0 / 6.0 | 2.2 / 5.9 | 2.3 / 6.8 | pass |
| `constant_median` | 15.7 / 72.2 | 43.2 / 235.6 | 27.1 / 103.6 | 27.7 / 95.8 | 29.9 / 108.8 | fail (never selectable) |

**Ranking, coverage and safety** (660 validation request-cells):

| | `r3_component` | `r3_additive` | `constant_median` |
| --- | ---: | ---: | ---: |
| Top-1, all five configurations | **96.2%** (635) | 97.3% (642) | 71.2% (470) |
| Top-1, lossless four | 93.9% | 93.8% | 72.7% |
| Agreement over the constant median (cluster bootstrap, 95% CI) | +165 (125 to 205) | +172 (131 to 213) | — |
| Mean regret, ms (95% CI) | 1.8 (0.8 to 3.0) | 1.0 (0.2 to 2.0) | 67.3 (55.5 to 79.4) |
| Coverage | 100%, all `interpolation` | 100% | 100% |
| Unsafe feasibility choices | 0 | 0 | 0 |

- **Observed fastest configurations:** the cloud in 470 request-cells, the edge in 133 and the int8 split in 57. `r3_component` chose 462, 138 and 60.
- **Interval coverage:** the training q95 intervals cover 95.0–97.6% of validation units per configuration (reported, not gated).

**Breakdowns (`r3_component`):**
- Every condition (V01–V06) and load state is within the limits.
- The weakest is L1/Q: the cloud is at median 10.2%, P90 26.5%; the splits at P90 17–18%.
- The long task is within 1.6% P90 for every configuration.
- The edge is weakest on two-crop images (median 8.3%).

**Decision:** the candidate `r3_component` passes all four conditions:
1. median and P90 APE are within limits for every configuration;
2. coverage is 100%;
3. top-1 agreement is at least the constant median's;
4. there are no unsafe feasibility choices.

It is selected. The additive fallback also passes but is not considered once the candidate passes. Neither model is refitted after validation, and G4 uses the frozen `r3_component`.

## Not in this record

The G5 sensing file (section 9) is fixed on training data before any G5 trace runs, and is made in the G5 step.

## Files

| Folder | Content |
| --- | --- |
| [candidate/](candidate/) | Pooling check, three calibrations, fit summary, training review, prediction manifest and sealed predictions: the commit before unsealing |
| [validation/](validation/) | Validation report, decision and freeze marker |
| [derivation/](derivation/) | Partition audit, profiles index and the path-mapping wrapper |
| [SHA256SUMS](SHA256SUMS) | Checksums |
