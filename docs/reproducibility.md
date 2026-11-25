# Reproducing the results

This branch (`feature/g2v3-main-campaign`) builds the G2 v3 main campaign ([protocol](protocols/g2-v3-protocol.md)). Each G2 v3 record is committed under `results/` with its checksums; this page lists the commands that regenerate it.

## Phase 2: scenario design

```bash
.venv/bin/python scripts/analysis/whatif_split.py all
```

`extract` reads the pilot's committed files from `main` at `58d9674` through `git show`, plus two archived inputs that are not in the repository: the pilot's derived training profiles (`artifacts/g2v2plus-aws-campaign-derived/profiles/`) and its campaign `network_baseline.json`. Their hashes are in `pilot_inputs.json`. `backtest` and `design` need only `pilot_inputs.json` and the committed r2 calibration. Neither needs a GPU or AWS.

## Phase 3: lossless transport

```bash
.venv-model/bin/python scripts/analysis/codec_ratio.py --output <file>          # needs a CUDA GPU and the pinned model
.venv/bin/python scripts/network/warm_transfer_check.py --transfers 20 --output <file>
.venv/bin/python scripts/network/warm_transfer_check.py --netem-delay-ms 10 ...  # gate L1, needs sudo tc
```

## Phase 4: lossy codec screen

The commands are in the [phase 4 record](../results/g2v3-lossy-codecs-20261124/README.md). The `vision` and `text` steps need a CUDA GPU and the pinned model; `score` needs the official evaluator under PyPy 2.7.

## Phase 5: configuration space and the r3 freeze

```bash
.venv/bin/python scripts/analysis/record_configuration_space.py --output <file>
```

It reads the configuration registry, the r3 specification and the phase 4 screen record; no GPU or AWS.

## Phase 6: requests and prompt rules

```bash
.venv/bin/python scripts/vqa/build_g2v3_requests.py candidates
.venv/bin/python scripts/vqa/build_g2v3_requests.py walk          # fetches COCO images
.venv/bin/python scripts/vqa/build_g2v3_requests.py calibration   # fetches COCO images
.venv-model/bin/python scripts/vqa/run_g2v3_prompt_rules.py vision   # CUDA GPU, pinned model
.venv-model/bin/python scripts/vqa/run_g2v3_prompt_rules.py text
.venv/bin/python scripts/vqa/run_g2v3_prompt_rules.py score --vqa-root <GT-Vision-Lab/VQA a013f00>   --python2 <PyPy 2.7> --output results/g2v3-requests-20261125/prompt_rules
.venv/bin/python scripts/vqa/build_g2v3_requests.py requests --short <selected> --long <selected>
```

`candidates` and `calibration` read the pilot's manifests from `main` at `58d9674` through `git show`, to exclude their questions and images. The phase 3 and 4 scripts read the pilot's short-task requests the same way (`scripts/analysis/pilot_inputs.py`), because gate C1 removed them from this branch.

## Phase 7: integration rehearsal (gate R1)

```bash
.venv-model/bin/python scripts/campaign/rehearse_g2v3.py --fresh
```

It runs the supervisor over loopback with the fake model and the real load processes on the CPU, injects the supervisor, C3-worker and tenant faults, and writes `artifacts/g2v3-rehearsal-report.json`. No GPU, no shaping. The protocol-level faults are in `tests/transport/test_g2v3_faults.py`, and the CI version of the rehearsal is `tests/campaign/test_g2v3_rehearsal.py`.

## The pilot study (G2 v2+, G3, G4, G5)

The pilot's sealed records, archived data inventory and analysis commands are on `main` at commit `58d9674`. To reproduce any pilot table or figure, check that commit out and follow its [reproducibility guide](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/docs/reproducibility.md). None of it needs a GPU or AWS.

Each pilot result is pinned by a git tag whose message records the image digest or the protocol and specification hashes:

| Tag | What it pins |
| --- | --- |
| `g2v2plus-campaign` | G2 v2+ campaign source (`d5e116c`), image `sha256:4049c069…`, protocol `a972ecdc…` |
| `g3-r2-specification`, `g3-r2-candidate`, `g3-passed` | Predictor r2: specification before fitting, frozen candidate with sealed predictions, G3 decision |
| `g4-specification`, `g4-passed` | G4 specification frozen before the evaluation cells were opened; G4 result |
| `g5-campaign`, `g5-freeze`, `g5-passed` | G5 campaign source (`6cf005f`, image `sha256:2cd3bd95…`), freeze record, G5 result |
| `final-analysis` | Final tables and figures |

The protocol text on this branch was edited for G2 v3 (passages about an earlier testbed removed), so its SHA-256 differs from the hash those tags record. The version the pilot ran under is the one at the tags.

## Tests

`.venv/bin/python -m pytest -q` needs no GPU and no data. It includes the G2 v3 repository check (gate X1, protocol section 14).
