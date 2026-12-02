# Documentation

Start with the [project README](../README.md) for the overview. This folder documents the experiment, the code, the infrastructure, the rules every measurement followed, and how to reproduce each result.

**Two runs.** The **main run, G2 v3** (24 November – 1 December 2026), is the thesis experiment and is complete. The earlier **test run, G2 v2+** (18–21 November 2026), with its own G3, G4 and G5, was the first end-to-end run on the same AWS pair; it motivated the main run's design. Its records are cited at commit `58d9674` and its tags.

> **Terminology.** The frozen protocols and specifications are kept verbatim, because their hashes are pinned. In them, and where the result records quote them, "the pilot" or "pilot study" means the test run, and the main run's steps are numbered as phases 0–11. Everywhere else, "pilot" means only the main run's short pilot before its campaign (gate WR). The [step table](experiment.md#how-the-main-run-was-carried-out) maps each phase number to its step.

## Reading order

| To learn | Read |
| --- | --- |
| What was tested, why, how it was carried out and what it found | [The experiment](experiment.md) |
| How the code is organised: packages, modules, scripts, configs, tests | [Code reference](code-reference.md) |
| The AWS deployment, Terraform, networking, security, monitoring and cost | [Infrastructure](infrastructure.md) |
| How to install and run everything | [Usage guide](usage.md) |
| How to collect new measurements on AWS | [AWS campaign runbook](runbooks/aws-campaign.md) |
| How to regenerate every table and figure | [Reproducing the results](reproducibility.md) |

## Main-run gates

| Gate | Step | Status |
| --- | --- | --- |
| P0: protocol frozen and tagged `g2v3-protocol` | Protocol freeze | **Passed**: commit `9d06b7b`, SHA-256 `cae21858…` |
| X1: no trace of an earlier testbed, CI green | Repository check | **Passed**; enforced on every run by [test_repository_terms.py](../tests/test_repository_terms.py) |
| W1: simulator reproduces the test run's winners; every option has a scenario that clears the margin rule | Scenario design | **Passed**: 22 of 22 test-run evaluation winners; qualifying cells: cloud 112, edge 12, split 4 ([record](../results/g2v3-scenario-design-20261124/README.md)) |
| L1: lossless configurations token-identical; warm 3 MB transfers beat cold at 20 ms RTT | Lossless transport | **Passed**: codec bit-exact (ratio 0.711); on the AWS edge at 20 ms RTT, warm transfers 27.3 ms against 167.9 ms cold ([record](../results/g2v3-phase8-setup-20261125/README.md)) |
| Q1 screen: lossy codecs within 1 pp of lossless, ≥ 95% identical answers, ≤ 150 KB | Lossy codec screen | **No compact codec passes** and no JPEG control passes; int8 re-confirmed (98.5% identical); WS4 dropped ([record](../results/g2v3-lossy-codecs-20261124/README.md)) |
| S1: r3 specification hashed and frozen | Configuration space and r3 freeze | **Passed**: [r3 specification](predictor-v2/r3-specification.md) frozen with SHA-256 `d6b93b8a…`; five configurations, 45,200 main-run attempts ([record](../results/g2v3-configuration-space-20261125/README.md)) |
| C1: loads live, fast rates verified, prompt rules executed, manifest frozen | Requests and loads | **Passed** for code and data: C3 workers and the tenant load pass their liveness tests; the rules selected P1 (80.75%) and E1; the 80-request manifest is frozen ([record](../results/g2v3-requests-20261125/README.md)). The live checks on the AWS pair ran in the testbed preflight |
| R1: mixed loopback rehearsal, 0 correctness mismatches | Integration rehearsal | **Passed**: 10/10 sub-blocks valid, 0 mismatches; supervisor, tenant and C3-worker faults recovered ([record](../results/g2v3-rehearsal-20261125/README.md)) |
| WR: edge, cloud and split each win a pilot cell outright | AWS testbed, calibration and pilot | **Passed** on the first round: split 6 cells, edge 7, cloud 26; C3 = two workers (5.43×), Q = one tenant (52.8%); grid frozen, tag `g2v3-freeze` ([testbed](../results/g2v3-phase8-setup-20261125/README.md), [pilot](../results/g2v3-pilot-20261126/README.md)) |
| **G2v3**: every sub-block passes the validity, rate, C3 and tenant gates | Main campaign | **Passed**: 316 of 316 sub-blocks valid, 45,200 attempts; tag `g2v3-campaign` ([record](../results/g2v3-campaign-20261127/README.md)) |
| **G3**: r3 validated once on the validation cells | Predictor r3 | **Passed**: `r3_component`, P90 APE 3.8–11.7%, top-1 96.2%; pooling with the test run failed, so main-run data only; tag `g2v3-g3-passed` ([record](../results/g2v3-r3-20261127/README.md)) |
| **G4** (SC4): median relative regret ≤ 5% in every load state | Offline selection | **Passed**: 0.0% in all seven load states; tag `g2v3-g4-passed` ([record](../results/g2v3-g4-20261127/README.md)) |
| **G5r3** (SC4 + SC5): live traces through all three win regions | Live adaptation | **Passed**: 176 ms faster than always-cloud (CI 161–194), 2.65% median regret, cloud 404 / edge 330 / split 316; tag `g2v3-g5-passed` ([record](../results/g2v3-g5-20261128/README.md)) |
| r3-final, the deployment model | r3-final | Fitted on all 22,600 request-cells; tag `g2v3-r3-final` ([record](../results/g2v3-r3-final-20261128/README.md)) |
| SC1–SC7 | Final analysis | SC1, SC2, SC4–SC7 pass; SC3 fails on one scenario (WE, 58.75%) ([record](../results/g2v3-final-analysis-20261201/README.md), [deviations register](protocols/g2-v3-deviations.md)) |
| — | Archive and teardown | Bucket mirrored and verified (41,273 objects, 0 problems), two tarballs restore-tested; main run cost USD 52.41 before tax; nothing left on AWS ([record](../results/archive-g2v3-20261201/README.md)) |
| — | Post-hoc analyses (exploratory) | Ten analyses run once from a plan frozen beforehand: baselines, workload mix, int8 long-answer quality, capacity, ablations, error tolerance, sensing, extrapolation, the analytical model, robustness ([plan](protocols/g2-v3-posthoc-plan.md), [record](../results/g2v3-posthoc-20261202/README.md)) |

## Test-run results (G2 v2+, at commit `58d9674`)

| Gate | Result | Record |
| --- | --- | --- |
| **G2 v2+** on AWS: five configurations, edge and cloud load, 43,200 requests in 196 sub-blocks | **Passed**: every sub-block valid, quality identical across configurations; the cloud wins 48 of 54 training cells and the edge 6; the split never wins | [Campaign](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/aws-campaign-20261119/README.md), [baseline report](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/aws-campaign-20261119/baseline/README.md) |
| **G3**: Predictor V2 r2 | **Passed**: validation P90 APE 1.4–6.0% per configuration, 98.3% top-1 agreement | [r2 record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/aws-campaign-20261119/predictor_r2/README.md), [specification](predictor-v2/r2-specification.md) |
| **G4**: selector against the measured oracle on unseen networks | **Passed**: median relative regret 0.00%, 42.6 ms faster than always-cloud | [G4 record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/aws-campaign-20261119/g4/README.md), [specification](predictor-v2/g4-specification.md) |
| **G5**: the live adaptive policy on dynamic traces | **Passed**: 118 ms (11.5%) faster than always-cloud, 2.2% median regret, quality unchanged | [G5 record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/g5-aws-20261120/README.md) |

The test run's [final analysis](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/final-analysis-20261121/README.md) and [archive record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/archive-20261121/README.md) are at the same commit.

## Protocols and specifications

These are frozen rule documents: each was committed before the data it governs, and several are pinned by hash. Their rules are not edited afterwards; later changes are separate amendments, collected in the deviations register. The test run's documents open with a one-line status banner saying which run they governed, what the main run reuses or replaces, and the tag that holds the original.

- [G2 v3 protocol](protocols/g2-v3-protocol.md): the main run's research question, factors, win scenarios, predictions, success criteria, analysis plan, gates, budget and repository check, with amendments A1–A8 inside it.
- G2 v3 amendments in their own files, so the pinned protocol keeps its hash: [A9](protocols/g2-v3-amendment-a9.md) (G5 on r3: traces, sensing, pilot, gate) and [A10](protocols/g2-v3-amendment-a10.md) (the edge-probe threshold).
- [G2 v3 deviations register](protocols/g2-v3-deviations.md): every change after freezing, every failed criterion, the operational events and the limitations.
- [G2 v3 post-hoc analysis plan](protocols/g2-v3-posthoc-plan.md): ten exploratory analyses, frozen before they ran; they add evidence and change no preregistered result.
- [Predictor r3 specification](predictor-v2/r3-specification.md): the main run's predictor (crop count, codec bytes and time, warm network, C3 and tenant load), the pooling check and the G5 sensing rules.
- [G4 specification on r3](predictor-v2/g4-r3-specification.md): the main run's selector evaluation and scenario criteria, frozen before the evaluation cells were opened.
- Test run: the [G2 v2 protocol](protocols/g2-v2-protocol.md) (with amendments A1, A2a and A2b inside it), amendments [A3](protocols/g2-v2-amendment-a3.md) (exposure of the validation and evaluation cells), [A4](protocols/g2-v2-amendment-a4.md) (G5), [A4a](protocols/g2-v2-amendment-a4a.md) (edge-probe shape) and [A4b](protocols/g2-v2-amendment-a4b.md) (background cloud sensing); the [r2 specification](predictor-v2/r2-specification.md) and the [G4 specification](predictor-v2/g4-specification.md). On `main`, passages of the G2 v2 protocol about an earlier testbed were removed; the tags record the version the test run used.

## Design

- [Adaptive runtime](design/adaptive-runtime.md): sensing, prediction and selection as one per-request policy (G5).
- [Correctness criteria](design/correctness-criteria.md): the heterogeneous-GPU correctness protocol `heterogeneous-v3`.
- [Selector and measured oracle](design/selector-and-oracle.md): selection rules, exclusions, oracle and regret.
- [Container runtime contract](design/container-runtime.md): the image, the services and their permissions on AWS.
- [Split boundary](design/split-boundary.md): where the vision–language split is taken in the pinned model.
- [Profile format](design/profile-format.md): timing boundaries and field definitions of the profile rows.
- The local prototype (one machine, three configurations, before AWS): [component predictor format](design/predictor-v1-format.md), [adaptive execution](design/adaptive-execution.md), [live monitor and trace replay](design/live-monitor-and-trace-replay.md), [paired evaluation protocol](design/evaluation-protocol.md).

## Results

Each main-run record is a folder under [`results/`](../results/) with its own README and `SHA256SUMS`. The folder names carry the date the record was made.

| Folder | Step | Content |
| --- | --- | --- |
| [g2v3-scenario-design-20261124](../results/g2v3-scenario-design-20261124/README.md) | Scenario design | Simulator inputs, backtest on the test run, scenario margins, gate W1 |
| [g2v3-transport-20261124](../results/g2v3-transport-20261124/README.md) | Lossless transport | Persistent transport, lossless bf16 codec ratio and times, loopback transfer checks |
| [g2v3-lossy-codecs-20261124](../results/g2v3-lossy-codecs-20261124/README.md) | Lossy codec screen | PCA basis fit and the quality screen (gate Q1) |
| [g2v3-configuration-space-20261125](../results/g2v3-configuration-space-20261125/README.md) | Configuration space and r3 freeze | The five configurations, quality floors, campaign size, gate S1 |
| [g2v3-requests-20261125](../results/g2v3-requests-20261125/README.md) | Requests and loads | The manifest, splits and long task, and the re-run prompt rules (gate C1) |
| [g2v3-rehearsal-20261125](../results/g2v3-rehearsal-20261125/README.md) | Integration rehearsal | Loopback rehearsal with injected faults (gate R1) |
| [g2v3-phase8-setup-20261125](../results/g2v3-phase8-setup-20261125/README.md) | AWS testbed | The rebuilt testbed, references, int8 confirmation, warm-transfer and codec checks |
| [g2v3-pilot-20261126](../results/g2v3-pilot-20261126/README.md) | Calibration and pilot | C3 and Q calibration, the 4,000-attempt pilot, gate WR |
| [g2v3-campaign-20261127](../results/g2v3-campaign-20261127/README.md) | Main campaign | Gate G2v3, interruptions, invalid attempts, data mirror |
| [g2v3-r3-20261127](../results/g2v3-r3-20261127/README.md) | Predictor r3 | Partitions, pooling check, fit, training review, sealed predictions, the single validation pass (G3) |
| [g2v3-g4-20261127](../results/g2v3-g4-20261127/README.md) | Offline selection | The frozen selector on the evaluation cells (G4) and SC1–SC3 |
| [g2v3-g5-20261128](../results/g2v3-g5-20261128/README.md) | Live adaptation | The live r3 policy on traces (G5r3), its pilot, calibration and references |
| [g2v3-r3-final-20261128](../results/g2v3-r3-final-20261128/README.md) | r3-final | The deployment model |
| [g2v3-final-analysis-20261201](../results/g2v3-final-analysis-20261201/README.md) | Final analysis | SC1–SC7, quality, cell tables, costs, predictions, scenarios, the thesis figures |
| [archive-g2v3-20261201](../results/archive-g2v3-20261201/README.md) | Archive and teardown | The verified data mirror, backup tarballs, restore test, AWS cost and teardown |
| [g2v3-posthoc-20261202](../results/g2v3-posthoc-20261202/README.md) | Post-hoc analyses | PH1–PH10: baseline policies, workload mix, int8 long-answer quality, cloud capacity, ablations, error tolerance, sensing errors, extrapolation, the analytical model, robustness |

The testbed folder keeps its original name `g2v3-phase8-setup-20261125` because a frozen dataset contract refers to it by path.
