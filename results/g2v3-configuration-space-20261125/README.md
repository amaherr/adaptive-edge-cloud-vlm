# G2 v3 configuration space, sensing and the r3 freeze (25 November 2026)

**Gate S1 passed.** The [r3 specification](../../docs/predictor-v2/r3-specification.md) is frozen with SHA-256 `d6b93b8a10c79982fd6ba1b869cce2044502bf316a34ec07a039d89719596660`, before any G2 v3 measurement exists. The protocol records it in [amendment A3](../../docs/protocols/g2-v3-protocol.md).

## How it was made

```bash
.venv/bin/python scripts/analysis/record_configuration_space.py \
  --output results/g2v3-configuration-space-20261125/configuration_space.json
```

The script reads the configuration registry (`scheduler/configuration.py`), the r3 specification and the lossy codec screen record. It needs no GPU, AWS or measured data.

## Configuration space

After gate Q1 (the lossy codec screen), the main campaign has five configurations ([configuration_space.json](configuration_space.json)):

| Configuration | Option | Payload | Quality floor |
| --- | --- | --- | --- |
| `edge/full` | Edge | none | Lossless |
| `cloud/raw_image` | Cloud | the JPEG | Lossless |
| `distributed/projected/synchronous` | Split | bf16 tensor, 2.99 MB | Lossless |
| `distributed/projected/bf16_zstd` | Split | bf16, byte planes + zstd (median ratio 0.711) | Lossless |
| `distributed/projected/int8` | Split | int8 tensor, 1.49 MB | Within 1.0 pp official VQA and ≥ 95% identical answers ([codec screen](../g2v3-lossy-codecs-20261124/screen/screen.json): 98.5%) |

- **Left out:** no compact codec and no `cloud/jpeg_lossy` quality passed Q1 (A2 rules 5 and 7).
- **Retired:** `distributed/projected/prompt_first`. Its server path, wire messages, execution policy and CLI options are removed. Its ID remains only so the pilot predictor r2 can replay pilot records.
- **Also removed:** the edge stage-preparation hook (`activate_stage`, `stage_prepare_ms`). The edge model is resident, so the hook always measured 0.

## Campaign size

| Block | Five configurations | Seven, as declared in section 7.2 |
| --- | ---: | ---: |
| Short, core | 32,000 | 44,800 |
| Short, extended | 9,600 | 13,440 |
| Long | 3,600 | 5,040 |
| **Total measured attempts** | **45,200** | 63,280 |

The protocol's estimate of 35–38 h of instance time for seven configurations scales to about 25–27 h.

## Sensing

- **Server queue:** the cloud server counts model requests waiting for the model or in service. It reports the count as `queue_length` in every health response and in every inference response's `server_state_*` fields, and reports `server_queue_at_arrival` per request. With one client the queue is 0 by design, so a nonzero value is a validity finding.
- **Tenant load:** the server's NVML sample adds `gpu_compute_processes`, from a count-only query that assumes no struct layout. The sensor exposes the queue length, the compute-process count and the GPU's used memory with every decision.
- **Load levels:** the sensor accepts ordered level rules for C3 and Q, each a threshold on one cloud reading, checked before the pilot's C2 power rule. r3 section 9 fixes how their thresholds are set on training data.

## Profiles

Every profile row adds:
- `codec_encode_ms` and `codec_decode_ms`: int8 quantization or codec coding, and its inverse on the server. They feed r3's coding term K;
- `server_queue_at_arrival`.

## Files

| File | Content |
| --- | --- |
| [configuration_space.json](configuration_space.json) | The five configurations with quality floors, the retired ID, the campaign size for five and seven configurations, and the SHA-256 of the r3 specification and the lossy codec screen |
| [SHA256SUMS](SHA256SUMS) | Checksums |
