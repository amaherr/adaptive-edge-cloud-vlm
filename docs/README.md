# Documentation

Start with the [project README](../README.md) for the overview. This folder documents the system and the experimental approach: the protocols, the specifications, the design of each component, the usage guide and the runbook.

**G2 v3** is the main campaign, run under the [G2 v3 protocol](protocols/g2-v3-protocol.md) and complete: the campaign, G3, G4, G5 and the final analysis. The G2 v2+ campaign on AWS and the G3, G4 and G5 evaluations built on it are its **pilot study**. Their sealed records are cited at commit `58d9674` and its tags.

## G2 v3 gates

| Gate | Phase | Status |
| --- | --- | --- |
| P0: protocol frozen and tagged `g2v3-protocol` | 0 | **Passed**: commit `9d06b7b`, SHA-256 `cae21858…` |
| X1: no trace of the earlier testbed, CI green | 1 | **Passed**; enforced on every run by [test_repository_terms.py](../tests/test_repository_terms.py) |
| W1: simulator reproduces the pilot's winners; every option has a scenario that clears the margin rule | 2 | **Passed**: 22 of 22 pilot evaluation winners; qualifying cells: cloud 112, edge 12, split 4 ([record](../results/g2v3-scenario-design-20261124/README.md)) |
| L1: lossless configurations token-identical; warm 3 MB transfers beat cold at 20 ms RTT | 3, 8 | **Passed**: codec bit-exact (ratio 0.711); on the AWS edge at 20 ms RTT, warm transfers 27.3 ms against 167.9 ms cold ([record](../results/g2v3-phase8-setup-20261125/README.md)) |
| Q1 screen: lossy codecs within 1 pp of lossless, ≥ 95% identical answers, ≤ 150 KB | 4 | **No compact codec passes** and no JPEG control passes; int8 re-confirmed (98.5% identical); WS4 dropped ([record](../results/g2v3-lossy-codecs-20261124/README.md)) |
| S1: r3 specification hashed and frozen | 5 | **Passed**: [r3 specification](predictor-v2/r3-specification.md) frozen with SHA-256 `d6b93b8a…`; five configurations recorded, 45,200 main-run attempts (amendment A3, [record](../results/g2v3-configuration-space-20261125/README.md)) |
| C1: loads live, fast rates verified, prompt rules executed, manifest frozen | 6 | **Code and data part passed**: C3 workers and the tenant load pass their liveness tests; the rules selected P1 (80.75%) and E1; the 80-request manifest is frozen and the pilot manifest removed (amendment A4, [record](../results/g2v3-requests-20261125/README.md)). Live checks on the AWS pair (C3 band, rates to 1 Gb/s) run in the phase 8 preflight |
| R1: mixed loopback rehearsal with every configuration, codec and load generator, 0 correctness mismatches | 7 | **Passed**: 10/10 sub-blocks valid, 0 mismatches; supervisor, tenant and C3-worker faults recovered; protocol faults tested (amendment A5, [record](../results/g2v3-rehearsal-20261125/README.md)) |
| WR: edge, cloud and split each win a pilot cell outright | 8 | **Passed** on the first round: split 6 cells (lossless and int8, long task at L0/C3), edge 7, cloud 26; C3 = two workers (5.43×), Q = one tenant (52.8%); grid frozen and tagged `g2v3-freeze` (amendment A8, [record](../results/g2v3-pilot-20261126/README.md)) |
| **G2v3**: every sub-block passes the validity, rate, C3 and tenant gates | 9 | **Passed**: 316 of 316 sub-blocks valid, 45,200 attempts; tag `g2v3-campaign` ([record](../results/g2v3-campaign-20261127/README.md)) |
| **G3**: r3 validated once on the validation cells | 10 | **Passed**: `r3_component` selected, P90 APE 3.8–11.7%, top-1 96.2%; pooling check failed, so G2 v3 data only; tag `g2v3-g3-passed` ([record](../results/g2v3-r3-20261127/README.md)) |
| **G4** (SC4): median relative regret ≤ 5% in every load state, evaluation cells | 10 | **Passed**: 0.0% in all seven load states; SC1 and SC2 pass, SC3 fails on WE (58.75%); tag `g2v3-g4-passed` ([record](../results/g2v3-g4-20261127/README.md)) |
| **G5r3** (SC4 + SC5): live traces through all three win regions | 10 | **Passed**: 176 ms faster than always-cloud (CI 161–194), 2.65% median regret, cloud 404 / edge 330 / split 316; amendments A9 and A10; tag `g2v3-g5-passed` ([record](../results/g2v3-g5-20261128/README.md)) |
| r3-final, the deployment model | 10 | Fitted on all 22,600 request-cells; tag `g2v3-r3-final` ([record](../results/g2v3-r3-final-20261128/README.md)) |
| Final analysis: SC1–SC7, quality, predictions, crossover maps, figures | 11 | SC1, SC2, SC4–SC7 pass; SC3 fails on one scenario ([record](../results/g2v3-final-analysis-20261201/README.md), [deviations register](protocols/g2-v3-deviations.md)) |
| Archive, cost and teardown | after 11 | Bucket mirrored and verified (41,273 objects, 0 problems), two tarballs restore-tested; G2 v3 cost USD 52.41 before tax; nothing left on AWS ([record](../results/archive-g2v3-20261201/README.md)) |

## Pilot results (G2 v2+, at commit `58d9674`)

| Gate | Result | Record |
| --- | --- | --- |
| **G2 v2+** on AWS: five configurations, edge and cloud load, 43,200 requests in 196 sub-blocks | **Passed**: every sub-block valid, quality identical across configurations; the cloud wins 48 of 54 training cells and the edge 6; split inference never wins | [Campaign](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/aws-campaign-20261119/README.md), [baseline report](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/aws-campaign-20261119/baseline/README.md) |
| **G3**: Predictor V2 r2 | **Passed**: validation P90 APE 1.4–6.0% per configuration, 98.3% top-1 agreement | [r2 record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/aws-campaign-20261119/predictor_r2/README.md), [specification](predictor-v2/r2-specification.md) |
| **G4**: selector against the measured oracle on unseen networks | **Passed**: median relative regret 0.00%, 42.6 ms faster than always-cloud | [G4 record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/aws-campaign-20261119/g4/README.md), [specification](predictor-v2/g4-specification.md) |
| **G5**: the live adaptive policy on dynamic traces | **Passed**: 118 ms (11.5%) faster than always-cloud, 2.2% median regret, quality unchanged | [G5 record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/g5-aws-20261120/README.md), [adaptive runtime](design/adaptive-runtime.md) |

The pilot's [final analysis](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/final-analysis-20261121/README.md) and [archive record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/archive-20261121/README.md) are on `main` too.

## Start here

- [Usage guide](usage.md): installation, every execution path, the CLI reference and running on two machines.
- [Reproducing the results](reproducibility.md): the commands for every G2 v3 record, and where the pilot's live.

## Protocols and specifications

- [G2 v3 protocol](protocols/g2-v3-protocol.md): the main campaign's research question, factors, win scenarios, predictions, success criteria, analysis plan, gates, budget and repository check, with amendments A1–A8 inside it.
- G2 v3 amendments in their own files, so the pinned protocol keeps its hash: [A9](protocols/g2-v3-amendment-a9.md) (G5 on r3: traces, sensing, pilot, gate) and [A10](protocols/g2-v3-amendment-a10.md) (the edge-probe threshold).
- [G2 v3 deviations register](protocols/g2-v3-deviations.md): every change after freezing, every failed criterion, and the limitations.
- [G2 v2 protocol](protocols/g2-v2-protocol.md): the pilot's design (prompt and long-task rules, dataset, splits, network grid, loads, validity gates), with amendments A1, A2a and A2b inside it. On this branch, passages about an earlier testbed were removed; the tags record the version the pilot ran under.
- Pilot amendments, in order: [A3](protocols/g2-v2-amendment-a3.md) (exposure of the validation and evaluation cells), [A4](protocols/g2-v2-amendment-a4.md) (G5: live adaptive policy, traces, gate), [A4a](protocols/g2-v2-amendment-a4a.md) (edge-probe shape), [A4b](protocols/g2-v2-amendment-a4b.md) (background cloud sensing).
- [Predictor V2 r2 specification](predictor-v2/r2-specification.md): the G3 models, fitting, coverage and gate, written before fitting.
- [Predictor r3 specification](predictor-v2/r3-specification.md): the G2 v3 predictor (crop count, codec bytes and time, warm network, C3 and tenant load), the pilot-pooling check and the G5 sensing rules, frozen at gate S1 before any G2 v3 data.
- [G4 specification on r3](predictor-v2/g4-r3-specification.md): G2 v3's selector evaluation and scenario criteria, frozen before the evaluation cells were opened.
- [G4 specification](predictor-v2/g4-specification.md): the pilot's selector evaluation (r2).

## Design

- [Adaptive runtime](design/adaptive-runtime.md): the configurations, live sensing, the r2 predictor and the selector as one per-request policy (G5).
- [Correctness criteria](design/correctness-criteria.md): the heterogeneous-GPU correctness protocol `heterogeneous-v3`.
- [Selector and measured oracle](design/selector-and-oracle.md): selection rules, exclusions, oracle and regret.
- [Container runtime contract](design/container-runtime.md): the image, the services and their permissions on AWS.
- [Split boundary](design/split-boundary.md): where the vision–language split is taken in the pinned model.
- [Profile format](design/profile-format.md): timing boundaries and field definitions of the profile rows.
- Local prototype (single machine, three configurations): [component predictor format](design/predictor-v1-format.md) (schema 1), [adaptive execution](design/adaptive-execution.md), [live monitor and trace replay](design/live-monitor-and-trace-replay.md), [paired evaluation protocol](design/evaluation-protocol.md).

## Runbook

- [AWS campaign](runbooks/aws-campaign.md): design decisions, infrastructure, image, references, settings, pilot, sessions, recovery, archive and teardown.

## Results

Each G2 v3 record is a folder under [`results/`](../results/) with its own README and checksums. The pilot's records are at commit `58d9674`.

| Folder | Content |
| --- | --- |
| [g2v3-scenario-design-20261124](../results/g2v3-scenario-design-20261124/README.md) | Phase 2: win-region simulator inputs, pilot backtest, scenario margins and gate W1 |
| [g2v3-transport-20261124](../results/g2v3-transport-20261124/README.md) | Phase 3: persistent transport, lossless bf16 codec ratio and times, loopback transfer checks |
| [g2v3-lossy-codecs-20261124](../results/g2v3-lossy-codecs-20261124/README.md) | Phase 4: PCA basis fit and the lossy codec quality screen |
| [g2v3-configuration-space-20261125](../results/g2v3-configuration-space-20261125/README.md) | Phase 5: the five-configuration space, quality floors, campaign size and the r3 freeze (gate S1) |
| [g2v3-requests-20261125](../results/g2v3-requests-20261125/README.md) | Phase 6: the G2 v3 manifest, splits and long task, and the re-run prompt rules (gate C1) |
| [g2v3-rehearsal-20261125](../results/g2v3-rehearsal-20261125/README.md) | Phase 7: loopback integration rehearsal with injected faults (gate R1) |
| [g2v3-phase8-setup-20261125](../results/g2v3-phase8-setup-20261125/README.md) | Phase 8, sessions 1 and 2: the rebuilt AWS testbed, references, int8 confirmation, warm-transfer and codec checks |
| [g2v3-pilot-20261126](../results/g2v3-pilot-20261126/README.md) | Phase 8, session 3: C3 and Q calibration, the 4,000-attempt pilot and gate WR |
| [g2v3-campaign-20261127](../results/g2v3-campaign-20261127/README.md) | Phase 9: the main campaign (gate G2v3), interruptions, invalid attempts, data mirror |
| [g2v3-r3-20261127](../results/g2v3-r3-20261127/README.md) | Phase 10: r3 partitions, pooling check, fit, training review, sealed predictions and the single validation pass (G3) |
| [g2v3-g4-20261127](../results/g2v3-g4-20261127/README.md) | Phase 10: the frozen selector on the evaluation cells (G4) and scenario criteria SC1–SC3 |
| [g2v3-g5-20261128](../results/g2v3-g5-20261128/README.md) | Phase 10: the live r3 policy on traces (G5r3), pilot, calibration and references |
| [g2v3-r3-final-20261128](../results/g2v3-r3-final-20261128/README.md) | Phase 10: r3-final, the deployment model |
| [g2v3-final-analysis-20261201](../results/g2v3-final-analysis-20261201/README.md) | Phase 11: SC1–SC7, quality, cell tables, costs, N predictions, scenarios and the thesis figures |
| [archive-g2v3-20261201](../results/archive-g2v3-20261201/README.md) | After phase 11: the verified data mirror, backup tarballs and restore test, the AWS cost, and the teardown of every AWS resource |

## Removed documents

Plans, roadmaps and phase reports were removed earlier so that this folder documents only the current system and approach. Their last versions:

| Document | Content |
| --- | --- |
| [`roadmap.md`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/8e322f3/docs/roadmap.md) | Thesis roadmap, phases 0–9 |
| [`g2-v2-plus-plan.md`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/8e322f3/docs/g2-v2-plus-plan.md) | G2 v2+ plan; cited by the G2 v2 protocol |
| [`g2-v2-plus-aws-roadmap.md`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/8e322f3/docs/g2-v2-plus-aws-roadmap.md) | The move to AWS, phases A–F; cited by the G2 v2 protocol |
| [`history/local-prototype-validation.md`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/8e322f3/docs/history/local-prototype-validation.md) | Local prototype phase reports |
| [`predictor-v2/specification.md`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/docs/predictor-v2/specification.md), [`predictor-v2/validation-report.md`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/docs/predictor-v2/validation-report.md) | Predictor V2 r1, which r2 replaced |
