# AWS campaign runbook

How to collect measurements on the AWS pair: build the infrastructure, deploy the image, build the correctness references, calibrate, run the pilot and the campaign, recover from failures, archive and tear down. It is written for the main run (G2 v3, 24 November – 1 December 2026) and applies unchanged to the test run (G2 v2+) and to G5 trace campaigns, which differ only in their grid and settings file.

To **regenerate the thesis tables and figures** from the archived data you need none of this: see [Reproducing the results](../reproducibility.md). What every AWS resource is and why is in [Infrastructure](../infrastructure.md).

> **State since 1 December 2026: nothing exists on AWS.** After the main run, as after the test run on 21 November, every stack was destroyed once the archive was verified, including the retained stack (artifact bucket, ECR repository, budget, data volumes), the host image and the Terraform state bucket. The raw data now lives only in the local mirrors and their backup tarballs: [main-run archive record](../../results/archive-g2v3-20261201/README.md), [test-run archive record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/archive-20261121/README.md). A new run starts from step 1 with a fresh `bootstrap` state bucket, and the images must be rebuilt, which gives new digests.

Related documents:
- [Infrastructure](../infrastructure.md): the pair, the stacks, the network, IAM, monitoring and cost control, with a deployment diagram.
- [Container runtime contract](../design/container-runtime.md): the image, the services and their permissions.
- [G2 v3 protocol](../protocols/g2-v3-protocol.md) (amendment A6 for the pilot and calibration) and [deviations register](../protocols/g2-v3-deviations.md): what a valid campaign is.
- [Adaptive runtime](../design/adaptive-runtime.md): the G5 policy.

## Prerequisites (on the workstation)

- AWS CLI v2 logged in with the profile `cloud-infrastructure` (`aws login --profile cloud-infrastructure`). A login lasts about 12 hours: renew it before long steps.
- Terraform 1.10.5 (checked against HashiCorp's `SHA256SUMS`), always run through `scripts/cloud/terraform_cloud.sh`, which bridges the CLI login into the pinned provider.
- The repository's `.venv`, for `adaptive_vlm.campaign.remote.SsmRunner`, which the steps below use to run a shell script on a host: `SsmRunner(instance_id, region=…, profile=…)(["bash", "-c", script, …])`.
- `artifacts/infra/terraform_outputs.json`: the instance IDs, bucket and ECR repository, exported after each apply (`terraform output -json`). It is git-ignored; never commit plans, state or outputs, which hold the account ID.

**Budget.** USD 180 for everything, with alerts at USD 60, 110 and 150 and a Budgets action that **stops both instances at USD 165**. The pair costs about USD 1.28/h on demand; the watchdog stops an instance after 15 minutes without a heartbeat or after 14 hours. Stop the instances between sessions.

## 1. Infrastructure

Terraform lives in `infra/terraform/` in five independent stacks: `bootstrap` (state bucket), `account-preflight` (GPU vCPU quota), `environments/cloud-retained` (bucket, ECR, budget, data volumes), `host-image` (the AMI) and `environments/cloud-v1` (network, IAM, instances, alarms, budget stop action). [Infrastructure](../infrastructure.md#terraform-stacks) describes each. Create them in that order.

For every change: `plan -out`, **review the plan**, then apply that saved plan. From `infra/terraform/environments/cloud-v1`:

```bash
bash ../../../../scripts/cloud/terraform_cloud.sh plan -input=false -out=../../../../infra/local/compute.tfplan
bash ../../../../scripts/cloud/terraform_cloud.sh apply ../../../../infra/local/compute.tfplan
```

Copy `terraform.tfvars.example` to the ignored `terraform.tfvars` first. Compute starts only with `enable_compute = true` and `launch_approved = true`. Interface endpoints stay off (`enable_private_endpoints = false`).

**Capacity.** `g6.xlarge` in us-east-1d often returns `InsufficientInstanceCapacity` on start. Retry (the cloud host needed five attempts on 1 December 2026), or create a one-instance capacity reservation in the instance's AZ, start into it, and cancel the reservation once the instance runs.

## 2. Image and data

1. **Source archive.** Commit, then upload `git archive` of the commit to `s3://<bucket>/cloud-v1/data/source/<commit>.tar.gz` with its `.sha256`.
2. **Build on the edge.** Debian's package mirrors need HTTP, which the hosts don't normally have. Open it only for the build: plan and apply with `-var build_http_egress=true`, build, then plan and apply with `false` again.
3. Run `scripts/cloud/bootstrap_host.sh` on each host through SSM, as root:
   - `bootstrap_host.sh edge <commit> <bucket> <commit-iso-date> <ecr-repository-url>` unpacks and checks the source archive into `/opt/adaptive-edge-cloud-vlm`, seeds `/srv/adaptive-vlm/data` from `s3://<bucket>/cloud-v1/data/dataset` (checked against its `SHA256SUMS`), fills the model cache through the adapter's pinned download, builds the image exactly as `build_cloud_image.py` does, verifies the cache with `container/verify_cache.py`, and pushes to ECR. It prints one JSON line with the image digest.
   - `bootstrap_host.sh cloud <commit> <bucket> <repository@sha256:…>` does the same but pulls the image by digest.
   - The 30 GB root holds one image plus one build: prune old images first, keeping the current digest.
4. **Write `/etc/adaptive-vlm.env`** on both hosts (`APP_IMAGE`, `MODEL_DIR`, `DATA_DIR`, `ARTIFACT_DIR`; see the [contract](../design/container-runtime.md#host-layout)).
5. **Start the cloud services:** `docker compose --env-file /etc/adaptive-vlm.env -f container/compose.cloud.yaml up -d --pull never`. Wait for the `"ready": true` line in `docker logs adaptive-vlm-inference`, with both `raw_image` and `projected_synchronous` in `supported_paths` and `reports_resource_state: true`.

Every session starts the same way: start both instances, keep the heartbeat fresh (a short `systemd-run` loop that touches `/srv/adaptive-vlm/artifacts/job.heartbeat` every minute), refresh the source to the frozen commit if needed, write the env file, and (cloud) start the services.

## 3. Correctness references

Preflight refuses to start without a same-device reference bundle built from the **frozen image**. Rebuild it whenever `src/` changes. `scripts/campaign/build_g2v2_reference.py` has four steps; run them inside the image (edge: `docker run --gpus all --network host --user 10001:10001` with the four mounts; cloud: `docker exec adaptive-vlm-inference python …`), with `--config configs/experiments/aws_vqa_v3.yaml --cache-dir /models` (long task: `aws_vqa_v3_long.yaml`, output under `reference-long/`):

| Where | Step | Output |
| --- | --- | --- |
| edge and cloud, in parallel | `runtime` | `<dir>/{edge,cloud}-runtime.json` |
| edge and cloud, in parallel | `same-device` | `<dir>/{edge,cloud}/` (every manifest request on each GPU; about an hour on the edge) |
| — | copy the cloud's folder and runtime file to the edge through S3 | |
| edge (cloud service running, no shaping) | `control`, then `control --payload int8` | `<dir>/control/`, `<dir>/control-int8/` |
| edge | `bundle --output <dir>/bundle --edge … --cloud … --control … --int8-control … --edge-runtime … --cloud-runtime …` | `<dir>/bundle/index.json` |

`<dir>` is `/artifacts/g2v3/reference` (main run; long task `/artifacts/g2v3/reference-long`) or `/artifacts/g5v3/reference` (G5). The test run used `/artifacts/g2v2/reference` and `/artifacts/g5/reference`. The bundle step verifies everything exactly as preflight will; any same-device mismatch stops it. Its index path goes in the settings' `same_device_reference_evidence`.

## 4. Settings

Copy the example into `/artifacts/settings/` on the edge and fill in the placeholders (`REPLACE-cloud-instance-id`, `REPLACE-artifact-bucket`):

| Campaign | Example | Grid | Output |
| --- | --- | --- | --- |
| Main run (G2 v3) | [`g2v3_aws.example.json`](../../configs/campaigns/g2v3_aws.example.json) | [`g2v3_grid.json`](../../configs/campaigns/g2v3_grid.json) (frozen copy of [`aws_grid_g2v3.json`](../../configs/profiles/aws_grid_g2v3.json)): 316 sub-blocks, 45,200 measured attempts; needs C3 and Q calibrated (section 5) | `/artifacts/g2v3/campaign` |
| Main-run pilot | [`g2v3_aws_pilot.example.json`](../../configs/campaigns/g2v3_aws_pilot.example.json) | [`aws_pilot_grid_g2v3.json`](../../configs/profiles/aws_pilot_grid_g2v3.json) | `/artifacts/g2v3/pilot` |
| Main-run fault drill | [`g2v3_aws_drill.example.json`](../../configs/campaigns/g2v3_aws_drill.example.json) | the main grid | `/artifacts/g2v3/drill`, never campaign data |
| G5 on r3 | the main-run example with the G5 grid and output | [`aws_g5_g2v3_traces.json`](../../configs/profiles/aws_g5_g2v3_traces.json): 66 segments; pilot [`aws_g5_g2v3_pilot.json`](../../configs/profiles/aws_g5_g2v3_pilot.json) | `/artifacts/g5v3/campaign`, `/artifacts/g5v3/pilot` |
| Test run (G2 v2+, at `58d9674`) | [`g2v2_aws.example.json`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/configs/campaigns/g2v2_aws.example.json) | [`aws_network_grid_v2plus.json`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/configs/profiles/aws_network_grid_v2plus.json): 196 sub-blocks, 43,200 attempts | `/artifacts/g2v2plus/campaign` |
| Test-run G5 (at `58d9674`) | [`g5_aws.example.json`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/configs/campaigns/g5_aws.example.json) | [`aws_g5_traces.json`](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/configs/profiles/aws_g5_traces.json): 80 segments, 14,400 attempts | `/artifacts/g5/campaign` |

The main fields:

| Field | Meaning |
| --- | --- |
| `platform: aws-linux` | NVML edge-memory gate; source identity from the image digest |
| `cloud_access` | `{"kind": "ssm", "instance_id": …}`: cloud control through SSM |
| `mode: remote` | Two hosts; netem on experiment traffic only (peer IP and ports 5050–5052, from `edge_address`) |
| `edge_memory_limit_mib`, `spill_margin_mib` | The L0 edge-memory gate: NVML used memory must stay this far below the limit |
| `checkpoint.s3_uri` | Every valid sub-block is copied here with a SHA-256 receipt |
| `heartbeat` | The watchdog heartbeat on both hosts |
| `max_restarts_per_subblock`, `max_subblock_attempts`, `max_failure_rate`, `stall_seconds` | Recovery limits (below) |

The grid pins the protocol's SHA-256 (`protocol_sha256`); preflight refuses a grid whose protocol doesn't match. The G5 grid also pins the frozen calibration, sensing and task-feature files under [`configs/g5/`](../../configs/g5/).

## 5. Rehearse, calibrate and pilot

Before any campaign, on the workstation:

```bash
.venv/bin/python -m ruff check . && .venv/bin/python -m mypy && .venv/bin/python -m pytest -q
.venv-model/bin/python scripts/campaign/rehearse_g2v3.py --fresh
.venv-model/bin/python scripts/campaign/rehearse_g5_g2v3.py              # for a G5 campaign
```

The loopback rehearsals run the full supervisor with the fake model, the real load processes on the CPU and injected faults (kill and resume, a killed load worker, a cloud worker or tenant killed mid sub-block); every check must be `true`.

On AWS, in this order ([amendment A6](../protocols/g2-v3-protocol.md)), inside the image on the edge with the cloud service up, the link unshaped and no edge load:
1. **Budget:** read the spend in Cost Explorer and set the budget and stop action (both stacks' `terraform.tfvars`). The protocol's rule is P + 150 with the stop at P + 140; the main run kept USD 180 and 165 (deviation D10).
2. **References:** the same-device bundles for both tasks (section 3).
3. **int8 confirmation** (A2 rule 8): the quality screen on the calibration questions and validation requests.
4. **Link checks:** `scripts/network/warm_transfer_check.py --netem-delay-ms 10` (gate L1); the rate verification at 300–1,000 Mb/s runs in every preflight.
5. **C3:** `python scripts/campaign/calibrate_g2v3_loads.py c3 --settings <pilot settings> --output /artifacts/g2v3/calibration/c3.json --write`.
6. **Q:** `python scripts/campaign/calibrate_g2v3_loads.py tenants --settings <pilot settings> --output /artifacts/g2v3/calibration/tenants.json --write`.
7. **Pilot:** run [`g2v3_aws_pilot.example.json`](../../configs/campaigns/g2v3_aws_pilot.example.json) like a campaign (section 6), then `python scripts/analysis/gate_wr.py --campaign /artifacts/g2v3/pilot --output /artifacts/g2v3/pilot-wr.json`.
8. **Freeze:** copy the calibrated levels, pin the image digest and the protocol hash in the grid, copy it to `configs/campaigns/` and tag `g2v3-freeze`.

For a **G5 campaign on r3** ([amendment A9](../protocols/g2-v3-amendment-a9.md)):
- **Sensing rules:** `scripts/campaign/build_g5_sensing.py --training <r3 training partition> --output <sensing template>` fixes the cloud rules on training data only.
- **Edge probe:** inside the image on the edge, `scripts/campaign/calibrate_edge_probe.py --edge-load-config configs/edge_load/aws_levels_v1.json --level L1 --device cuda:0 --samples 60 --sensing-template configs/g5/g2v3_sensing_template.json --output /artifacts/g5v3/edge_probe_calibration.json --sensing-output /artifacts/g5v3/sensing.json`. It writes the threshold and reports go or no-go (the main run's no-go led to [A10](../protocols/g2-v3-amendment-a10.md)).
- **Pilot and freeze:** run the G5 pilot grid, apply A9's go/no-go rules, then pin the calibration, sensing and task-feature files in the trace grid. A no-go needs a dated amendment before anything else is collected. Pilot data is never campaign data.

## 6. Run a session

On the edge, from `/opt/adaptive-edge-cloud-vlm`:

```bash
. /etc/adaptive-vlm.env
CAMPAIGN_SETTINGS=/artifacts/settings/g2v3_aws.json docker compose --env-file /etc/adaptive-vlm.env \
  -f container/compose.orchestrator.yaml run -d --name g2v3-main orchestrator \
  run --settings /artifacts/settings/g2v3_aws.json
```

Replace `run` with `preflight` (in the foreground, without `-d`) to check everything without measuring. `run` repeats the preflight on every start, including resumes:
- the pinned protocol hash and the same image digest on both hosts;
- the cloud ports, health and model fingerprint;
- free disk and GPU memory, the reference bundle and runtime versions;
- the GPU correctness smoke (`cloud_container_smoke.py`: 12 training requests through every configuration).

Then, per sub-block (or G5 segment), the supervisor shapes both hosts, measures the link (`network_pre.json`), starts the edge and cloud loads, runs the interleaved benchmark, stops the loads, measures again (`network_post.json`), clears the shaping, validates the sub-block and copies it to S3.

**Monitor** from the workstation, through SSM: `/artifacts/g2v3/campaign/status.json` (`state`, `stage`, `measured_attempts` out of `target_attempts`, `valid_subblocks`), the count of `subblocks/*/validation_report.json` with `"valid": true`, and `docker logs g2v3-main`. A heartbeat line appears every 30 s. Save `docker logs` before removing the container (`docker rm g2v3-main`) after each session.

**End a session:** `docker stop -t 200 g2v3-main` (the supervisor stops its benchmark and loads and clears the shaping), check that no benchmark is left (`ps -ww`; torch processes are named `pt_main_thread`) and that the qdisc is back to default, then stop both instances. **Resume** by running the same command: valid sub-blocks are re-verified and skipped, and the interrupted sub-block is run again under the same plan.

The main campaign took two sessions (about 25 h of instance time); the test run's campaign took three (about 22 h).

## 7. Recovery

| Event | Automatic handling | What to do |
| --- | --- | --- |
| CUDA context failure on the edge | Benchmark exits 75; sub-block resumed, up to `max_restarts_per_subblock` | Nothing, unless restarts run out |
| Edge load died | Benchmark exits 76; resumed with a new generator | Nothing, unless restarts run out |
| Cloud load worker died | The sub-block fails its gate (load not alive in the responses), moves to `invalid/` and reruns | Nothing, unless it fails `max_subblock_attempts` times |
| Sub-block fails a gate (drops, probes out of tolerance, spill, failures above `max_failure_rate`) | Moved to `invalid/<id>-<time>` and rerun whole | Read `reasons` in its `validation_report.json` |
| No committed attempt for `stall_seconds` | Child process tree stopped; campaign fails | Check the cloud service and the link, then rerun |
| Orchestrator killed | Its children exit with the container; leftovers are reaped at the next start | Rerun |
| Instance stopped (watchdog, budget action, capacity) | Nothing runs; EBS keeps the state | Start, prepare, rerun |
| AWS login expired | SSM calls from the workstation fail; the campaign on the edge continues until the 14 h watchdog | Log in again |
| iperf3 summary missing, or no CUDA device at start | Retried within the sub-block (three iperf3 attempts; CUDA waited for up to 60 s) | Nothing, unless retries run out |

Never delete lock files, `shaping_active.json`, journals or `invalid/` to force progress.

## 8. Campaign output

`/artifacts/<campaign>/campaign/` contains:
- `campaign_plan.json`: the frozen contract, including the sub-block order (G5: traces shuffled per repetition, segments in order). A resume with changed inputs is refused.
- `network_baseline.json`, `host_preflight.json` and `preflights/`.
- `subblocks/<cell>-r<rep>/` (G5: `<trace>-s<i>-<cell>-r<rep>/`), each with `plan.json`, `network_pre.json`, `network_post.json`, `qdisc_before.json`, `qdisc_after.json`, `run/` (`interleave.json` and one folder per placement with `plan.json`, `run_manifest.json`, `requests.jsonl`, `summary.json`), `restarts.jsonl` and `validation_report.json`.
- `invalid/`, `stray_processes.jsonl`, `status.json` and `campaign.log`.

## 9. After the run

1. **Copy the data volumes to S3** (`cloud-v1/{edge,cloud}/ebs-final/`), then **mirror the bucket** locally and verify every object by key, size and MD5. Pack the mirror and the derived data into tarballs with SHA-256 files, restore-test them against the records' checksums, and copy them off the workstation. The archive records show the result: [main run](../../results/archive-g2v3-20261201/README.md), [test run](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/archive-20261121/README.md).
2. **Derive and analyse:** the commands per table are in [Reproducing the results](../reproducibility.md).
3. **Commit the record** under `results/<campaign>-<date>/` with `SHA256SUMS`, and tag the campaign commit.
4. **Tear down:** plan `-destroy` in `cloud-v1`, review, apply. The retained stack, the host image and the state bucket carry `prevent_destroy`: to remove them, verify the local mirror and the backup first, lift the protection and set `force_destroy` / `force_delete` in the working tree only (never in a commit), and destroy through reviewed plans in the order `cloud-retained`, `host-image`, then `bootstrap` (move its state to a local file first). Image Builder leaves the AMI, its snapshot and a log group behind; remove them by hand.

## 10. Lessons from the main run

Problems met on AWS during the main run, each of which cost time once:

- **Don't build an image while references run on the same host.** The edge bootstrap prunes every unused image (`docker image prune -af`) before it builds. That deleted the image the reference steps were using, and the following build ran out of disk without its layer cache. Build first, then run references, or build on a host that runs nothing else.
- **The hosts aren't logged in to ECR between bootstraps.** `docker run <repository>@sha256:…` works only while that image is local. After a prune, re-run the bootstrap (which logs in and pulls) rather than expecting a pull.
- **Keep 5 GB free on the cloud root.** The 30 GB root holds about two images. Remove the previous campaign image after switching, or preflight stops with "insufficient free disk space on cloud".
- **Run analysis containers as root, read-only.** The supervisor writes sub-block plans readable only by root (mode 600), so an analysis run as uid 10001 cannot read them.
- **The AWS login lasts about 12 hours.** A session driver that outlives it cannot stop the run before the 14 h watchdog, and the watchdog then stops both hosts mid-sub-block. Renew the login before a long session, or plan the restart inside the login's lifetime.
- **Don't copy files through SSM output.** SSM truncates long output, and printing adds a trailing newline that changes the file's hash. Move files through S3 instead.
- **Keep a failed campaign container's log.** Start the supervisor without `--rm` and save `docker logs` before each restart; the first unexplained failure of the main campaign was lost because its container removed itself.
