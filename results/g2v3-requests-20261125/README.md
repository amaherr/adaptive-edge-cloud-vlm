# G2 v3 requests and prompt rules (25 November 2026)

**Gate C1, code and data part: passed.** The rules of protocol section 3.3 selected **P1** and **E1**, so the pilot prompts carry over. The 80-request manifest, its splits and the 40-request long task are frozen. Amendment A4 records every number below.

## How it was made

The commands are in [docs/reproducibility.md](../../docs/reproducibility.md) (requests and prompt rules): `build_g2v3_requests.py` (candidates, walk, calibration, requests) and `run_g2v3_prompt_rules.py` (vision, text, score).

## Requests

- **Candidates:** seed 6421, 800 candidates, excluding 420 pilot questions and images.
- **Walk:** filled 40 two-crop and 40 multi-crop requests from the first 279 candidates.
- **Splits:** 40/20/20 short and 20/10/10 long requests, half of each split 2-crop.
- **Manifest:** SHA-256 `3aff15c4…9c6d`; long manifest `5ae00f2d…6b33`.

## Prompt rules (200 calibration questions)

The rules ran on the development host's CUDA GPU (not a reported testbed), with vision and language in separate processes on the token-identical projected-feature split.

| Template | Official accuracy, lowercased / unchanged (%) | Mean output tokens | 32-token cap hits |
| --- | --- | ---: | ---: |
| P0 (reference) | 4.25 / 3.75 | 12.21 | 15 |
| **P1** | **80.75 / 54.75** | 1.46 | 0 |
| P2 | 79.30 / 53.80 | 1.61 | 0 |
| P3 | 73.80 / 48.80 | 1.79 | 0 |
| **E1** | timed only | 32.00 | 200 |
| E2 | timed only | 30.61 | 171 |
| E3 | timed only | 29.81 | 171 |

## Files

| File | Content |
| --- | --- |
| [prompt_rules/selection.json](prompt_rules/selection.json) | Every metric, both rules and the decisions |
| [prompt_rules/predictions/](prompt_rules/predictions/) | Short-task answers (unchanged and lowercased) and official scores |
| [prompt_rules/long_runs/](prompt_rules/long_runs/) | Long-task answers and token IDs |
| [SHA256SUMS](SHA256SUMS) | Checksums |
