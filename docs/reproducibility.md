# Reproducing the results

G2 v3 is the main run ([protocol](protocols/g2-v3-protocol.md), [the experiment](experiment.md)). Each of its records is committed under `results/` with its checksums; this page lists the commands that regenerate them, step by step in the order the main run took.

**Data you need:**
- **From scenario design to the integration rehearsal:** only the committed files, plus the test run's inputs from commit `58d9674`.
- **From the AWS testbed to the final analysis:** the archived campaign data, which is not in the repository. The AWS bucket no longer exists; everything is in the [G2 v3 archive](../results/archive-g2v3-20261201/README.md)'s mirror tarball (`aws-s3-mirror-g2v3-20261201.tar.gz`, SHA-256 `b9109212…`):
  - the main campaign: `cloud-v1/edge/g2v3-main-full/` in the mirror, or the archive inside it, `g2v3-campaign-20261127.tar.gz` (SHA-256 `5b2364d6…`), unpacked to `artifacts/g2v3-main/`;
  - G5: `cloud-v1/edge/g5v3-full/`, or `g2v3-g5-20261128.tar.gz` (SHA-256 `8e938ad1…`), unpacked to `artifacts/g5v3/`;
  - the r3 workspace (`<ws>` below), with the sealed files the G3 record pins: the archive's derived tarball (`derived-g2v3-20261201.tar.gz`, SHA-256 `a7e3e1b8…`).

None of the analyses below needs a GPU or AWS.

## Scenario design (gate W1)

```bash
.venv/bin/python scripts/analysis/whatif_split.py all
```

`extract` reads the test run's committed files from `main` at `58d9674` through `git show`, plus two archived inputs that are not in the repository: the test run's derived training profiles (`artifacts/g2v2plus-aws-campaign-derived/profiles/`) and its campaign `network_baseline.json`. Their hashes are in `pilot_inputs.json`. `backtest` and `design` need only `pilot_inputs.json` and the committed r2 calibration. Neither needs a GPU or AWS.

## Lossless transport (gate L1)

```bash
.venv-model/bin/python scripts/analysis/codec_ratio.py --output <file>          # needs a CUDA GPU and the pinned model
.venv/bin/python scripts/network/warm_transfer_check.py --transfers 20 --output <file>
.venv/bin/python scripts/network/warm_transfer_check.py --netem-delay-ms 10 ...  # gate L1, needs sudo tc
```

## Lossy codec screen (gate Q1)

The commands are in the [lossy codec record](../results/g2v3-lossy-codecs-20261124/README.md). The `vision` and `text` steps need a CUDA GPU and the pinned model; `score` needs the official evaluator under PyPy 2.7.

## Configuration space and the r3 freeze (gate S1)

```bash
.venv/bin/python scripts/analysis/record_configuration_space.py --output <file>
```

It reads the configuration registry, the r3 specification and the codec screen record; no GPU or AWS.

## Requests and prompt rules (gate C1)

```bash
.venv/bin/python scripts/vqa/build_g2v3_requests.py candidates
.venv/bin/python scripts/vqa/build_g2v3_requests.py walk          # fetches COCO images
.venv/bin/python scripts/vqa/build_g2v3_requests.py calibration   # fetches COCO images
.venv-model/bin/python scripts/vqa/run_g2v3_prompt_rules.py vision   # CUDA GPU, pinned model
.venv-model/bin/python scripts/vqa/run_g2v3_prompt_rules.py text
.venv/bin/python scripts/vqa/run_g2v3_prompt_rules.py score --vqa-root <GT-Vision-Lab/VQA a013f00>   --python2 <PyPy 2.7> --output results/g2v3-requests-20261125/prompt_rules
.venv/bin/python scripts/vqa/build_g2v3_requests.py requests --short <selected> --long <selected>
```

`candidates` and `calibration` read the test run's manifests from `main` at `58d9674` through `git show`, to exclude their questions and images. The transport and codec scripts read the test run's short-task requests the same way (`scripts/analysis/pilot_inputs.py`), because gate C1 removed them from the repository.

## Integration rehearsal (gate R1)

```bash
.venv-model/bin/python scripts/campaign/rehearse_g2v3.py --fresh
```

It runs the supervisor over loopback with the fake model and the real load processes on the CPU, injects the supervisor, C3-worker and tenant faults, and writes `artifacts/g2v3-rehearsal-report.json`. No GPU, no shaping. The protocol-level faults are in `tests/transport/test_g2v3_faults.py`, and the CI version of the rehearsal is `tests/campaign/test_g2v3_rehearsal.py`.

## AWS testbed, calibration and pilot (gate WR)

The commands are in the [AWS runbook](runbooks/aws-campaign.md) section 5 and in the [testbed](../results/g2v3-phase8-setup-20261125/README.md) and [pilot](../results/g2v3-pilot-20261126/README.md) records. Gate WR re-scores a pilot output:

```bash
.venv/bin/python scripts/analysis/gate_wr.py --campaign <pilot output> --output <file>
```

## Main campaign (gate G2v3)

The campaign itself needs the AWS pair (runbook sections 6–9). Its record ([campaign](../results/g2v3-campaign-20261127/README.md)) summarises `status.json` and every sub-block's `validation_report.json` from the archive.

## Predictor r3, offline selection, live adaptation and r3-final (G3, G4, G5)

The r3 derivation runs from an extract of `git archive g2v3-freeze`, because the reference verifier hashes every module under `src/`. The [r3 record](../results/g2v3-r3-20261127/README.md) section 1 gives the commands and its [`derive_wrapper.py`](../results/g2v3-r3-20261127/derivation/derive_wrapper.py). In outline:

```bash
# from the g2v3-freeze extract, with PYTHONPATH=<extract>/src
python derive_wrapper.py features|profiles|partitions --campaign artifacts/g2v3-main/campaign   --contract <contract with local reference paths> --output <workspace> [--splits ...] [--sealed-root ...]
# from the repository
.venv/bin/python scripts/prediction/run_predictor_r3.py pool --partitions <ws>/partitions   --pilot-training <r2 training partition> --output <ws>/fit
.venv/bin/python scripts/prediction/run_predictor_r3.py fit --partitions <ws>/partitions --fit <ws>/fit
.venv/bin/python scripts/prediction/run_predictor_r3.py review --fit <ws>/fit
.venv/bin/python scripts/prediction/run_predictor_r3.py predict --partitions <ws>/partitions --fit <ws>/fit --output <ws>/predictions
.venv/bin/python scripts/prediction/run_predictor_r3.py validate --partitions <ws>/partitions --fit <ws>/fit   --predictions <ws>/predictions --output <ws>/validation          # once only
.venv/bin/python scripts/prediction/run_g4_r3.py evaluate --specification results/g2v3-g4-20261127/g4_specification.json   --specification-sha256 95bcaad4d73a322b583a956cd0a2d093c27140ec8152265e7f67eef2ab22548f   --calibration results/g2v3-r3-20261127/candidate/calibration_r3_component.json   --campaign artifacts/g2v3-main/campaign --profiles <evaluation profiles> --features <ws>/task_features --output <dir>
.venv/bin/python scripts/campaign/analyze_g5_r3.py --campaign artifacts/g5v3/campaign   --grid configs/profiles/aws_g5_g2v3_traces.json --output <file>
.venv/bin/python scripts/prediction/fit_r3_final.py --partitions <ws>/partitions --campaign artifacts/g2v3-main/campaign   --evaluation-profiles <evaluation profiles> --features <ws>/task_features   --frozen results/g2v3-r3-20261127/candidate/calibration_r3_component.json --output <dir>
```

- **Single-pass steps:** `validate` and `evaluate` refuse to run a second time, so a re-run uses a fresh output folder.
- **G5 sensing:** the rules come from `scripts/campaign/build_g5_sensing.py --training <ws>/partitions/training.jsonl`.

## Final analysis and figures

```bash
.venv/bin/python scripts/vqa/score_campaign_vqa.py --campaign artifacts/g2v3-main/campaign   --split-file configs/evaluation/vqa_split_v3.json --manifest data/manifests/vqa_v2_g2v3/vqa_v2_g2v3.jsonl   --questions <VQA questions> --annotations <VQA annotations> --vqa-root <GT-Vision-Lab/VQA a013f00>   --python2 <PyPy 2.7> --work-dir <dir> --output <file> --splits training validation evaluation --unseal-evaluation
.venv/bin/python scripts/analysis/g2v3_final_analysis.py --campaign artifacts/g2v3-main/campaign --output <dir>
.venv/bin/python scripts/analysis/g2v3_figures.py --analysis <dir> --partitions <ws>/partitions --output <dir>
```

The outputs are the [final analysis](../results/g2v3-final-analysis-20261201/README.md): its JSON tables, its quality files, and six SVG figures with their CSVs.

## Post-hoc analyses

```bash
.venv/bin/python scripts/analysis/g2v3_posthoc.py --campaign artifacts/g2v3-main/campaign   --g5-campaign artifacts/g5v3/campaign --workspace <ws> --output results/g2v3-posthoc-20261202
```

It runs PH1–PH10 of the [post-hoc plan](protocols/g2-v3-posthoc-plan.md) in about two minutes, reading the PH3 rubric classes from `ph3_ratings.json` in the output folder; every draw is seeded, so a rerun reproduces the [record](../results/g2v3-posthoc-20261202/README.md) byte for byte.

## The test run (G2 v2+, G3, G4, G5)

The test run's sealed records, archived data inventory and analysis commands are at commit `58d9674`. To reproduce any of its tables or figures, check that commit out and follow its [reproducibility guide](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/docs/reproducibility.md). None of it needs a GPU or AWS.

Each test-run result is pinned by a git tag whose message records the image digest or the protocol and specification hashes:

| Tag | What it pins |
| --- | --- |
| `g2v2plus-campaign` | G2 v2+ campaign source (`d5e116c`), image `sha256:4049c069…`, protocol `a972ecdc…` |
| `g3-r2-specification`, `g3-r2-candidate`, `g3-passed` | Predictor r2: specification before fitting, frozen candidate with sealed predictions, G3 decision |
| `g4-specification`, `g4-passed` | G4 specification frozen before the evaluation cells were opened; G4 result |
| `g5-campaign`, `g5-freeze`, `g5-passed` | G5 campaign source (`6cf005f`, image `sha256:2cd3bd95…`), freeze record, G5 result |
| `final-analysis` | Final tables and figures |

G2 v3's tags: `g2v3-protocol` (gate P0), `g2v3-freeze` (the frozen grid and image source), `g2v3-campaign`, `g2v3-g3-passed`, `g2v3-g4-passed`, `g2v3-g5-passed` and `g2v3-r3-final`.

The protocol text was edited for G2 v3 (passages about an earlier testbed removed), so its SHA-256 differs from the hash those tags record. The version the test run used is the one at the tags.

## Tests

`.venv/bin/python -m pytest -q` needs no GPU and no data. It includes the G2 v3 repository check (gate X1, protocol section 14).
