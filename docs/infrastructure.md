# Infrastructure

Everything the experiments ran on: the AWS deployment, the Terraform that defines it, the host image, the containers, traffic shaping, remote control, monitoring and cost control. The step-by-step procedure that uses it is the [AWS campaign runbook](runbooks/aws-campaign.md). How the application runs inside the containers is the [container runtime contract](design/container-runtime.md).

> **Current state (since 1 December 2026): nothing exists on AWS.** After the main run (G2 v3), the data was mirrored, verified and archived, and every stack was destroyed, including the state bucket ([archive record](../results/archive-g2v3-20261201/README.md)). This page describes the deployment as it ran; the code in `infra/` recreates it from scratch.

## Contents

- [Deployment at a glance](#deployment-at-a-glance)
- [The edge–cloud pair](#the-edgecloud-pair)
- [Terraform stacks](#terraform-stacks)
- [Network](#network)
- [Security groups and IAM](#security-groups-and-iam)
- [Compute and host bootstrap](#compute-and-host-bootstrap)
- [Host image](#host-image)
- [Storage: S3, ECR and data volumes](#storage-s3-ecr-and-data-volumes)
- [Containers on the hosts](#containers-on-the-hosts)
- [Traffic shaping](#traffic-shaping)
- [Remote control through SSM](#remote-control-through-ssm)
- [Monitoring and alerts](#monitoring-and-alerts)
- [Cost control and actual cost](#cost-control-and-actual-cost)
- [Workstation tooling and CI](#workstation-tooling-and-ci)
- [Lifecycle](#lifecycle)
- [Design decisions](#design-decisions)

## Deployment at a glance

Two GPU instances in one subnet of one availability zone (us-east-1d). The **edge** (a quarter of an L4, standing in for a resource-constrained device) runs the experiment supervisor and the edge half of every configuration. The **cloud** (a full L4) runs the inference server. All management goes through AWS Systems Manager; there is no SSH and no inbound rule from the internet.

![AWS deployment: the edge and cloud instances in one subnet of VPC 10.42.0.0/16 in us-east-1, managed through Systems Manager, with S3, ECR, CloudWatch, SNS, EC2 Image Builder, IAM and AWS Budgets](figures/aws-deployment.svg)

1. **Provisioning.** Terraform on the workstation creates every stack; the state lives in a versioned S3 bucket.
2. **Host image.** EC2 Image Builder bakes one AMI for both hosts: Ubuntu 22.04, the pinned GRID driver 580.159.03, Docker and the NVIDIA Container Toolkit.
3. **Control.** The workstation runs shell scripts on the hosts through Systems Manager Run Command. The edge's supervisor controls the cloud the same way, and its role may command only the instance tagged `Role=cloud`.
4. **Images.** Through the internet gateway (outbound HTTPS only), the edge builds the application image and pushes it to ECR; both hosts run it by digest.
5. **Experiment traffic.** Edge to cloud on TCP 5050–5052 only, shaped on both hosts by classified `tc netem`; everything else is unshaped.
6. **Data.** Through the S3 gateway endpoint, both hosts read the dataset and source archives, and each writes only its own prefix: checkpoints, references and final volume copies. Each host keeps its working data on an encrypted 20 GiB gp3 volume.
7. **Telemetry.** Per-minute host metrics and container logs go to CloudWatch; its alarms notify SNS by email.
8. **Cost control.** AWS Budgets alerts at USD 60, 110 and 150 and stops both instances at USD 165; a watchdog on each host stops it after 15 idle minutes or 14 hours.

The instances, security groups, roles, alarms and budget action belong to the disposable compute stack; the buckets, repository, budget and data volumes to the retained stack; the AMI pipeline to its own stack with a separate build VPC (`10.43.0.0/16`). The figure uses the official [AWS Architecture Icons](https://aws.amazon.com/architecture/icons/) and adapts to light and dark mode; [`scripts/docs/aws_deployment_diagram.py`](../scripts/docs/aws_deployment_diagram.py) regenerates it from the icon package.

## The edge–cloud pair

| | Edge | Cloud |
| --- | --- | --- |
| Instance | `g6f.2xlarge`: ¼ NVIDIA L4 (L4-6Q vGPU, 6,144 MiB), 8 vCPU, 32 GiB RAM | `g6.xlarge`: NVIDIA L4 (23,034 MiB), 4 vCPU, 16 GiB RAM |
| Private address | 10.42.1.10 | 10.42.1.20 |
| Inventory file | [`aws_edge_g6f_2xlarge.yaml`](../configs/hardware/aws_edge_g6f_2xlarge.yaml) | [`aws_cloud_g6_xlarge.yaml`](../configs/hardware/aws_cloud_g6_xlarge.yaml) |
| Runs | The campaign supervisor (orchestrator container), the resident edge model, the in-process edge load (L1), the edge side of the shaping | `adaptive-server` on 5050, iperf3 on 5051, the TCP echo probe on 5052, the cloud load workers (C2, C3) and tenants (Q) |
| Disks | 30 GiB encrypted gp3 root, 20 GiB encrypted gp3 data volume at `/srv/adaptive-vlm` | same |
| On-demand price | about USD 0.48/h of the pair's 1.28/h | about USD 0.80/h |

- **Why this pair:** the edge GPU was accepted on fit and stability (three 100-request runs: median CV 0.05%, p90/median ≤ 1.10), and the model fits resident (peak 4,781 of 6,144 MiB). The cloud is about 4× faster per request, a real capability gap.
- **Unshaped link:** same-AZ traffic has an RTT of 0.2–0.25 ms and well over 1 Gb/s, so netem alone sets the experiment's network conditions.
- **Instance types are validated in Terraform:** the edge may only be `g6f.2xlarge` or the protocol's fallback `g4dn.xlarge`; the cloud `g6.xlarge`, or `g6.2xlarge` if the CPU guard fails.

## Terraform stacks

Terraform 1.10.5 with the AWS provider pinned in each stack's `.terraform.lock.hcl`. Five independent root modules, each with its own state; four keep it in the S3 state bucket with native S3 locking (`use_lockfile`).

| Stack | Path | Holds | Lifetime |
| --- | --- | --- | --- |
| Bootstrap | [`infra/terraform/bootstrap`](../infra/terraform/bootstrap/README.md) | The Terraform state bucket (versioned, SSE-S3, public access blocked, TLS-only policy) | Created once, `prevent_destroy`; its own state is local until the bucket exists, then migrated into it |
| Account preflight | [`infra/terraform/account-preflight`](../infra/terraform/account-preflight/README.md) | A Service Quotas request: 16 on-demand G and VT vCPUs (`L-DB2E81BA`) | Account administration only; no billable resources |
| Retained | [`infra/terraform/environments/cloud-retained`](../infra/terraform/environments/cloud-retained/README.md) | Artifact bucket, ECR repository, the budget and its alerts, both data volumes | Survives compute teardown; `prevent_destroy` on the bucket, repository and volumes |
| Host image | [`infra/terraform/host-image`](../infra/terraform/host-image/README.md) | EC2 Image Builder component, recipe, infrastructure and distribution configuration, the build VPC and IAM | Builds only with `enable_build = true`; the built image has `prevent_destroy` |
| Compute | `infra/terraform/environments/cloud-v1` | VPC, subnet, routes, S3 endpoint, security groups, IAM roles, both instances and volume attachments, alarms, log group, SNS, the budget stop action | Disposable; reads the retained stack's outputs through `terraform_remote_state` |

```mermaid
flowchart TB
    B["bootstrap<br/>state bucket"] -->|holds state of| R & H & C
    R["environments/cloud-retained<br/>bucket · ECR · budget · data volumes"]
    H["host-image<br/>Image Builder → AMI"]
    C["environments/cloud-v1<br/>network · security · compute · observability · budget action"]
    R -->|remote state: bucket ARN, ECR ARN,<br/>budget name, volume IDs, AZ| C
    H -.->|AMI ID in terraform.tfvars| C
    P["account-preflight<br/>GPU vCPU quota"] -.->|quota before launch| C
```

**Shared modules** in `infra/terraform/modules/`:

| Module | Resources | Used by |
| --- | --- | --- |
| `network` | VPC `10.42.0.0/16`, subnet `10.42.1.0/24` (no public IP on launch by default), internet gateway, route table with `0.0.0.0/0`, S3 gateway endpoint; optional interface endpoints for SSM, ECR, logs and monitoring (off) | compute stack |
| `security` | One security group and one IAM role and instance profile per role (`edge`, `cloud`), the rules and policies below | compute stack |
| `compute` | Both instances, the data-volume attachments (`/dev/sdf`), cloud-init rendered from `infra/cloud-init/<role>.yaml` | compute stack |
| `observability` | Log group `/adaptive-vlm/cloud-v1` (365 days), SNS topic with an email subscription, the alarms below | compute stack |
| `storage` | Artifact bucket (versioning, SSE-S3, public access block, TLS-only policy), ECR repository (immutable tags, scan on push, AES256) | retained stack |
| `budgets` | The annual cost budget from 1 November 2026, alerts at absolute amounts and at 100% forecast | retained stack |

**Safety rails in the code:**
- **Launch gate:** instances are created only with `enable_compute = true` and `launch_approved = true`, and only when the retained stack's budget and bucket match the compute stack's variables (a `precondition` on the instances).
- **Volumes:** both data volumes must exist in the selected AZ (second `precondition`).
- **Retained resources** are listed in `removed { lifecycle { destroy = false } }` blocks in the compute stack, so forgetting them there never deletes data.
- **Terraform tests** (`tests/*.tftest.hcl` in the compute, retained and host-image stacks) check these rules in CI.
- **Never committed:** `terraform.tfvars`, state, plans and outputs, which hold the account ID and an email address. Each stack has a `terraform.tfvars.example`.

## Network

| Item | Value |
| --- | --- |
| VPC | `10.42.0.0/16`, DNS support and hostnames on |
| Subnet | `10.42.1.0/24` in us-east-1d |
| Instance addresses | Fixed private IPs (edge `.10`, cloud `.20`), plus an auto-assigned public IPv4 each, outbound only |
| Routes | `0.0.0.0/0` to the internet gateway; the S3 prefix list to the gateway endpoint |
| S3 | Gateway endpoint (free): bucket traffic stays inside AWS |
| SSM, ECR, CloudWatch | Over HTTPS through the internet gateway. Interface endpoints exist in the module but stay off (`enable_private_endpoints = false`): seven of them would cost about USD 51 a month even with compute stopped |
| Build-time HTTP | `build_http_egress = true` opens TCP 80 out of the edge only while it builds the application image (Debian package mirrors); it is closed again afterwards |

## Security groups and IAM

**Security groups:**

| Group | Direction | Port | Peer |
| --- | --- | --- | --- |
| edge, cloud | egress | 443 | `0.0.0.0/0` (AWS APIs) |
| cloud | ingress | 5050, 5051, 5052 | edge group only |
| edge | egress | 5050, 5051, 5052 | cloud group only |
| edge | egress (build only) | 80 | `0.0.0.0/0` |

There is no other ingress: no SSH, no public inference port.

**Instance roles** (one per host):

| Permission | Edge | Cloud | Scope |
| --- | --- | --- | --- |
| `AmazonSSMManagedInstanceCore` | yes | yes | managed by SSM |
| `cloudwatch:PutMetricData` | yes | yes | namespace `AdaptiveVLM/CloudV1` only |
| CloudWatch Logs write | yes | yes | log group `/adaptive-vlm/cloud-v1` |
| ECR pull | yes | yes | the project repository |
| ECR push | yes | — | the project repository (the edge builds the image) |
| S3 list | yes | yes | prefix `cloud-v1/*` |
| S3 get and put | `cloud-v1/edge/*` | `cloud-v1/cloud/*` | own prefix only |
| S3 get | yes | yes | `cloud-v1/data/*` (shared dataset and source archives) |
| `ssm:SendCommand` | yes | — | document `AWS-RunShellScript`, only to instances tagged `Role=cloud` and `Project=adaptive-edge-cloud-vlm` |

**Other roles:** the budget action's role (`AWSBudgetsActions_RolePolicyForResourceAdministrationWithSSM`, assumed by `budgets.amazonaws.com`) and the Image Builder role (Image Builder and SSM managed policies, plus `s3:GetObject` on the one pinned GRID driver object).

**Instance metadata:** IMDSv2 only (`http_tokens = required`, hop limit 1).

## Compute and host bootstrap

Each instance boots the private host AMI with a role-specific cloud-init file ([`infra/cloud-init/`](../infra/cloud-init/)), rendered by the compute module with the data volume ID, the region and the cost limits. Cloud-init:

1. **Starts the cost watchdog first** (`cloud-vlm-watchdog.timer`, every minute). It shuts the host down when uptime passes the session ceiling (`experiment_max_runtime_hours`, 14 h) or when `/srv/adaptive-vlm/artifacts/job.heartbeat` has not been touched for `idle_timeout_minutes` (15 min). It stops the services first; EBS keeps the data.
2. **Mounts the data volume** with [`mount-data.sh`](../infra/runtime/mount-data.sh): waits up to 15 minutes for the exact Nitro device of the Terraform-owned volume ID (Terraform attaches it after boot), formats it as ext4 only if it carries no signature at all, refuses any other filesystem, adds it to `fstab` by UUID, and creates the directory tree owned by UID 10001.
3. **Configures Docker for the GPU** (`nvidia-ctk runtime configure`).
4. **Starts the metrics timer** ([`publish-metrics.sh`](../infra/runtime/publish-metrics.sh), every minute): `IdleSeconds` since the heartbeat, `StorageUsedPercent` of the data volume, `GPUUtilization`.
5. **Starts the CloudWatch agent**, which ships the cloud-init log and every container's JSON log to `/adaptive-vlm/cloud-v1`.

The application itself is installed per session by [`scripts/cloud/bootstrap_host.sh`](../scripts/cloud/bootstrap_host.sh), sent through SSM (runbook section 2): it unpacks a committed source archive from S3, seeds the data directory, fills the model cache, and builds (edge) or pulls (cloud) the image by digest.

## Host image

One private AMI serves both roles. EC2 Image Builder builds it from a pinned Ubuntu 22.04 base (`ami-033ea4ff4a9c726dc`, Canonical, 21 October 2026) on a `g6f.2xlarge` in its own throw-away VPC (`10.43.0.0/16`, HTTP and HTTPS egress only), using [`infra/runtime/build-host.sh`](../infra/runtime/build-host.sh):

- **NVIDIA GRID driver 580.159.03** from AWS's driver bucket, checked against a pinned SHA-256 before installation (the vGPU needs the GRID driver); `nouveau` blacklisted;
- Docker with Compose v2, the NVIDIA Container Toolkit from NVIDIA's signed repository, iperf3, iproute2, the AWS CLI and the CloudWatch agent;
- a provenance folder `/usr/local/share/cloud-vlm-host/` with the package list, installer hashes, kernel, GPU inventory and tool versions;
- a 2-hour build deadline, and no model packages or weights.

Image Builder's test phase checks the driver version, Docker Compose, the toolkit and the agent. The recipe version is `1.1.0` (30 GiB root). The image used by the main run was `adaptive-vlm-host-1.1.0-2026-11-25T17-08-29.832Z`.

## Storage: S3, ECR and data volumes

**Artifact bucket** (`adaptive-vlm-artifacts-<account>-us-east-1`): versioned, SSE-S3, all public access blocked, a policy that denies non-TLS requests. Its layout:

| Prefix | Content | Written by |
| --- | --- | --- |
| `cloud-v1/data/source/` | `git archive` tarballs of each deployed commit, with `.sha256` | workstation |
| `cloud-v1/data/dataset/` | The frozen manifests and images, with `SHA256SUMS` | workstation |
| `cloud-v1/edge/<campaign>/` | Every valid sub-block (checkpoint with a SHA-256 receipt), full campaign syncs, references, archives | edge |
| `cloud-v1/cloud/<campaign>/` | The cloud's reference runs and runtime records | cloud |
| `cloud-v1/{edge,cloud}/ebs-final/` | Final copy of each data volume's artifacts | each host |

**ECR repository** `adaptive-vlm-cloud-v1`: immutable tags (the tag is the source commit), scan on push, AES256. Hosts always run an image **by digest**. Each image was about 4.1 GB; the main run used `sha256:8c3b1291…` (built from `g2v3-freeze`) and G5 `sha256:4187f400…`.

**Data volumes** (one per host, 20 GiB, encrypted gp3), mounted at `/srv/adaptive-vlm`:

| Folder | Content |
| --- | --- |
| `models/` | The pinned Moondream2 cache (3.6 GB), mounted read-only into containers |
| `data/` | Manifests and images, seeded from S3 |
| `artifacts/` | Campaign output, settings, references, logs, the watchdog heartbeat and the runtime caches (`runtime-cache/{modules,cuda,triton,torch}`) |

## Containers on the hosts

One application image runs every service (details in the [container runtime contract](design/container-runtime.md)):

| Host | Service | Compose file | User | Extra capabilities |
| --- | --- | --- | --- | --- |
| Cloud | `inference` (`adaptive-vlm-inference`): `adaptive-server` on 10.42.1.20:5050, reporting GPU state and load heartbeats | [`compose.cloud.yaml`](../container/compose.cloud.yaml) | 10001 | none |
| Cloud | `iperf` (iperf3 server, 5051) and `echo` (`tcp_rtt_probe.py server`, 5052) | same | 10001 | none |
| Edge | `orchestrator`: the campaign supervisor (`run_g2v2_campaign.py`), which runs the benchmark and edge load as children | [`compose.orchestrator.yaml`](../container/compose.orchestrator.yaml) | 0 | `NET_ADMIN` (tc), `DAC_OVERRIDE` |
| Edge | `benchmark`: smoke and diagnostic runs | [`compose.edge.yaml`](../container/compose.edge.yaml) | 10001 | none |

Every service: host networking, read-only root filesystem, all other capabilities dropped, `no-new-privileges`, tmpfs `/tmp`, rotated JSON logs, a 180 s stop grace period, models mounted read-only.

## Traffic shaping

Only experiment traffic is shaped, on both hosts' own interfaces (`campaign/network.py` `classified_commands`): a `prio` root qdisc with three bands sends everything to band 1, which is unshaped. `flower` filters move TCP packets to the peer's IP on ports 5050–5052 to band 3, whose child is `netem` with the condition's rate, delay and a fixed packet limit. The edge matches destination ports (its requests); the cloud matches source ports (its responses). SSM, S3, ECR and CloudWatch traffic bypasses the shaping (a 60 MB S3 sync at a 5 Mb/s condition took 2.2 s).

```mermaid
flowchart LR
    P["Packet leaving a host"] --> F{"flower filter:<br/>TCP to the peer's IP,<br/>port 5050–5052?"}
    F -- yes --> N["band 3 → netem<br/>rate R, delay RTT/2,<br/>limit N packets"] --> W["wire"]
    F -- no --> D["band 1, unshaped<br/>(SSM, S3, ECR, CloudWatch)"] --> W
```

Each host delays its own egress by half the condition's added RTT (`Condition.egress_delay_ms`), and both apply the rate. Every sub-block checks the result: iperf3 rate within ±20% in both directions, echo RTT within max(5 ms, 20%) of baseline plus the added RTT, zero netem drops before and after, and the qdisc back to default afterwards. `tcp_slow_start_after_idle` is set to 0 on both hosts and checked in preflight, so warm connections stay warm.

## Remote control through SSM

The workstation and the edge both drive hosts through SSM Run Command (`AWS-RunShellScript`, as root on the host), wrapped by `adaptive_vlm.campaign.remote.SsmRunner`.

```mermaid
sequenceDiagram
    participant W as Workstation
    participant SSM as Systems Manager
    participant E as Edge host (orchestrator)
    participant C as Cloud host
    W->>SSM: send-command (bootstrap, start supervisor, status)
    SSM->>E: run script as root
    E->>SSM: send-command to Role=cloud only
    SSM->>C: tc qdisc, docker inspect, docker exec (load start/stop), heartbeat touch
    C-->>SSM: stdout (one JSON object)
    SSM-->>E: GetCommandInvocation
    Note over E,C: Per sub-block or heartbeat interval, never per request
```

- Root in an SSM shell cannot signal processes inside a container (AppArmor), so every load control goes through `docker exec adaptive-vlm-inference python -m adaptive_vlm.benchmark.cloud_load …` (or `tenant_load`).
- SSM output is truncated and gains a trailing newline: files always move through S3, never through command output.

## Monitoring and alerts

| Alarm | Metric | Fires when |
| --- | --- | --- |
| `cloud-v1-<role>-status` | `AWS/EC2 StatusCheckFailed` | > 0 for 2 minutes |
| `cloud-v1-<role>-idle` | `AdaptiveVLM/CloudV1 IdleSeconds` | ≥ the idle timeout |
| `cloud-v1-<role>-storage` | `StorageUsedPercent` | ≥ 85% for 2 minutes |
| `cloud-v1-<role>-missing-telemetry` | `IdleSeconds` sample count | fewer than 1 sample for 5 minutes (missing data counts as breaching) |

All alarms notify the SNS topic `adaptive-vlm-cloud-v1-alerts` (email). The campaign itself reports progress in `status.json` on the edge, read over SSM.

## Cost control and actual cost

Four independent limits:

1. **Budget** `adaptive-vlm-cloud-v1`: USD 180 for everything since 1 November 2026 (annual, so it accumulates), with email alerts at USD 60, 110 and 150 actual, and at 100% forecast.
2. **Budget action:** at USD 165 of actual spend, AWS Budgets runs `STOP_EC2_INSTANCES` on both instances automatically. It does not cap billing: EBS and S3 keep accruing.
3. **Watchdog** on each host: stop after 15 idle minutes or 14 hours of uptime.
4. **Procedure:** instances are stopped between sessions; on-demand only (the spot quota was 0).

**Actual cost** (Cost Explorer, before tax):

| Period | USD |
| --- | ---: |
| Test run (G2 v2+, G5 and earlier setup), 1–23 November 2026 | 59.54 |
| Main run (G2 v3: testbed, pilot, main campaign, G5), 24–30 November 2026 | 52.41 |
| November tax | 15.67 |
| **Total** | **127.62** |

EC2 compute was 96% of the main run's spend; the main campaign's two days cost USD 22.86 and 20.53. No budget action ever fired. Details: [cost.json](../results/archive-g2v3-20261201/cost.json).

## Workstation tooling and CI

- **AWS login:** AWS CLI v2 with the profile `cloud-infrastructure` (`aws login`). A session lasts about 12 hours.
- **Terraform through [`scripts/cloud/terraform_cloud.sh`](../scripts/cloud/terraform_cloud.sh):** writes a git-ignored AWS config whose profile `cloud-terraform` uses a `credential_process` ([`aws_credential_process.sh`](../scripts/cloud/aws_credential_process.sh)) that exports the CLI login's temporary credentials. The pinned provider never sees long-lived keys.
- **Other cloud scripts** (`scripts/cloud/`): account preflight evidence (`cloud_aws_preflight.py`), clean image build and push (`build_cloud_image.py`, `publish_cloud_image.py`, `write_image_provenance.py`), runtime and baseline checks (`validate_cloud_runtime.py`, `verify_cloud_baseline.py`) and the container smoke (`cloud_container_smoke.py`).
- **Local helpers** live in `infra/local/` (git-ignored): plans, outputs and the session scripts used to drive SSM.
- **CI** ([`.github/workflows/cloud-infrastructure.yml`](../.github/workflows/cloud-infrastructure.yml)), on changes to `infra/`, `container/`, `configs/` or the cloud scripts: `terraform fmt -check`, then `init -backend=false`, `validate` and `test` for every stack, with Terraform 1.10.5.

## Lifecycle

```mermaid
flowchart TB
    subgraph UP["Build up (once)"]
        direction LR
        A["bootstrap<br/>state bucket"] --> B["account-preflight<br/>GPU quota"] --> C["cloud-retained<br/>bucket · ECR ·<br/>budget · volumes"] --> D["host-image<br/>build AMI"] --> E["cloud-v1<br/>network · IAM ·<br/>instances"]
    end
    subgraph RUN["Run (per session)"]
        direction LR
        F["start instances"] --> G["bootstrap_host.sh<br/>image · data · cache"] --> H["services and<br/>supervisor"] --> I["stop instances"]
    end
    subgraph DOWN["Wind down (once)"]
        direction LR
        J["ebs-final sync"] --> K["mirror bucket<br/>and verify"] --> L["tarballs and<br/>restore test"] --> M["destroy cloud-v1 →<br/>cloud-retained → host-image<br/>→ bootstrap"]
    end
    UP --> RUN --> DOWN
```

Every change is `plan -out`, review, then `apply` of that saved plan. Teardown of the protected stacks lifts `prevent_destroy` in the working tree only, never in a commit. The main run's teardown is recorded in the [archive record](../results/archive-g2v3-20261201/README.md#teardown).

## Design decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Placement | One AZ, one subnet with no inbound rules from the internet | Both instance types had capacity in us-east-1d; same-AZ RTT of 0.2–0.25 ms lets netem set the conditions |
| Edge residency | The whole model stays resident on the edge | It fits (peak 4,781 of 6,144 MiB), so configuration switches cost nothing |
| Edge load | In-process generator on its own CUDA stream | A second CUDA process does not fit next to the resident model on the vGPU |
| Remote control | SSM behind the same runner interface as a local runner | No SSH keys, no inbound ports; the edge may command only the cloud |
| Supervisor | One orchestrator container on the edge with `NET_ADMIN` | Shaping, the benchmark and the GPU in one place |
| Source identity | Same image digest and `org.opencontainers.image.revision` on both hosts | There is no `.git` in the image |
| Shaping | Classified netem on the peer IP and ports | Control-plane traffic stays unshaped |
| Egress | Public IPv4 without inbound rules, plus the free S3 gateway endpoint | Interface endpoints cost about USD 51 a month even when stopped |
| Checkpoints | Every valid sub-block copied to S3 with a SHA-256 receipt | The data volume stays the primary copy; S3 survives an instance loss |
| Root volume | 30 GiB | Holds about two application images; 5 GB must stay free on the cloud |
| Cost | USD 180 ceiling, stop action at 165, watchdog, on-demand | The spot quota was 0 |
