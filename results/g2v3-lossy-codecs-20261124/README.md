# G2 v3 lossy payload codecs (24–25 November 2026)

**Gate Q1 screen: no compact codec passes, and no `cloud/jpeg_lossy` control passes.** The candidates, the screen data and the rule were fixed in [amendment A2](../../docs/protocols/g2-v3-protocol.md) and committed (`8cbfbd7`) before any lossy codec was implemented or run. Under A2 rule 7:

- the compact split scenario WS4 is dropped;
- the int8 and lossless long-task scenarios carry the split;
- the main campaign runs without a compact codec and without `cloud/jpeg_lossy`.

The pilot's int8 passes again (98.5% identical answers). Full-width int4 passes too (98.0%), but it is a diagnostic: at 840 KB it is far above the 150 KB limit.

The screen ran on the development host's GPU, which is not a reported testbed: quality only, every variant against lossless on the same device.

## How it was made

```bash
.venv-model/bin/python scripts/analysis/fit_pca_basis.py --record results/g2v3-lossy-codecs-20261124/pca_fit.json
.venv-model/bin/python scripts/analysis/codec_screen.py vision
.venv-model/bin/python scripts/analysis/codec_screen.py text
.venv/bin/python scripts/analysis/codec_screen.py score --questions <VQA questions> --annotations <VQA annotations> \
  --vqa-root <GT-Vision-Lab/VQA a013f00> --python2 <PyPy 2.7> --output results/g2v3-lossy-codecs-20261124/screen
```

- **PCA basis** ([pca_fit.json](pca_fit.json)): fitted on the 60 pilot short-task training images, 43,740 projected vectors of 2,048 dimensions. The kept components explain 74.3% of the variance at 128, 83.2% at 256 and 90.9% at 512. The basis ships with the package (`transport/codecs/data/pca-projected-v1.npz`, SHA-256 `4d389e43…`).
- **Screen:** the pilot's 200 calibration questions with prompt P1. The vision encoder runs once per image (original, and JPEG quality 75, 50 and 30). Each codec round-trips the original tensor, and the language model answers every variant. The pinned official evaluator scores every variant unchanged and lowercased.

## Results

Lossless: **56.7%** official accuracy unchanged, **79.2%** lowercased. These match the pilot's P1 calibration figures. The bf16 tensor is 2,985,984 bytes; the original JPEG median is 150,929 bytes.

| Variant | Kind | Median payload (bytes) | Accuracy unchanged / lowercased (%) | Identical to lossless | Q1 |
| --- | --- | ---: | --- | ---: | --- |
| `pool196-pca256-int8` | compact | 50,572 | 50.70 / 69.70 | 71.5% | fail |
| `pca128-int8` | compact | 94,774 | 52.75 / 72.25 | 73.0% | fail |
| `pool196-pca512-int8` | compact | 100,748 | 51.55 / 71.05 | 72.5% | fail |
| `pca256-int4` | compact | 104,980 | 55.40 / 76.40 | 85.5% | fail |
| `pca256-int8-zstd` | compact | 145,166 (max 151,047) | 56.60 / 77.60 | 86.5% | fail (also over 150 KB) |
| `pca512-int4-zstd` | compact | 192,220 | 56.30 / 77.80 | 90.0% | fail (also over 150 KB) |
| `int8` (the pilot's) | diagnostic | 1,494,450 | 56.70 / 79.70 | 98.5% | pass |
| `int4` (groups of 32) | diagnostic | 839,812 | 56.35 / 79.35 | 98.0% | pass |
| `pool196` | diagnostic | 802,820 | 52.95 / 71.95 | 74.5% | fail |
| `pca256` (float16) | diagnostic | 373,252 | 55.95 / 76.95 | 86.5% | fail |
| `pca512` (float16) | diagnostic | 746,500 | 56.30 / 78.30 | 89.5% | fail |
| `jpeg75` | cloud | 45,987 | 57.00 / 79.00 | 91.0% | fail |
| `jpeg50` | cloud | 31,141 | 58.15 / 81.65 | 90.5% | fail |
| `jpeg30` | cloud | 22,437 | 58.30 / 79.80 | 90.5% | fail |

**What the diagnostics show:**
- **Pooling** is the costliest step: 2 × 2 pooling alone, sent in float16, keeps only 74.5% of answers. The fine token grid carries information the language model uses.
- **PCA** hurts too. Even 512 components in float16, which explain 91% of the variance, keep only 89.5% of answers. The remaining variance matters.
- **Quantization** is cheap: int8 and int4 over the full 2,048 dimensions both stay above 95%.

So compact payloads lose quality through dimensionality and token reduction, not through quantization.

**JPEG re-encoding** keeps accuracy (within 0.2 pp, and higher at quality 30 and 50) but changes 9–10% of the answers. It therefore fails the identical-answer criterion, which A2 applies to the cloud control and the lossy splits alike.

**Codec times on the development host:** 9–14 ms to encode and 5–10 ms to decode for the PCA variants, and 9.1 ms and 4.4 ms for int4 ([codec_sizes.json](screen/codec_sizes.json)).

## Consequences for G2 v3

- **The main campaign has five configurations:** `edge/full`, `cloud/raw_image`, `distributed/projected/synchronous`, `distributed/projected/bf16_zstd` and `distributed/projected/int8`. No compact codec passed (A2 rule 7), and no JPEG quality passed, so there is no `cloud/jpeg_lossy` control to run (A2 rule 5). The protocol's section 7.2 size shrinks accordingly. The next step, configuration space, records it.
- **Scenarios:** WS4 is dropped. Scenario design had not kept it either, since no cell cleared the margin rule. The split rests on WS1 (lossless) and WS2 (int8).

## Files

| File | Content |
| --- | --- |
| [pca_fit.json](pca_fit.json) | PCA fitting images, vectors, explained variance and the basis hash |
| [screen/screen.json](screen/screen.json) | Accuracy of every variant, identical shares, payload sizes, the A2 rule per variant and the selection |
| [screen/predictions/](screen/predictions/) | Official-format answers of every variant |
| [screen/codec_sizes.json](screen/codec_sizes.json) | Per-request coded size, encode and decode time |
| [screen/vision.json](screen/vision.json) | Original and re-encoded JPEG sizes |
| [SHA256SUMS](SHA256SUMS) | Checksums |
