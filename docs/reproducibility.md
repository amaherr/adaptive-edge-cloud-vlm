# Reproducing the results

This branch (`feature/g2v3-main-campaign`) builds the G2 v3 main campaign ([protocol](protocols/g2-v3-protocol.md)). It holds no measured records yet: each G2 v3 record will be committed under `results/` with its checksums, and this page will list the commands that regenerate its tables and figures.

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
