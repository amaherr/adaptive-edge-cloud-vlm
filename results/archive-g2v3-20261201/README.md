# G2 v3 archive, cost and teardown (1 December 2026)

After the final analysis, the G2 v3 data on AWS was copied, verified, packed into two tarballs and restore-tested. Then every AWS resource of the project was destroyed. **The local mirror and the two tarballs are now the only copies of the raw data.**

## What is archived

**1. The whole artifact bucket**, mirrored to `artifacts/aws-s3-mirror-g2v3/` and verified on 1 December 2026 ([bucket_receipt.json](bucket_receipt.json)):

| Check | Result |
| --- | --- |
| Objects | 41,273 (1.22 GB) |
| Verified by MD5 | 41,272 |
| Multipart upload, verified by size | 1 (the main campaign's archive tarball) |
| Missing, wrong size or wrong MD5 | **0** |
| Local files not in the bucket | 0 |

- **Per-object listing:** `artifacts/archive-g2v3-20261201/bucket_objects.csv`, SHA-256 `f24e350d…0ce0c` (`objects_csv_sha256` in the receipt).
- **Earlier versions not kept:** the bucket was versioned. Its 836 earlier versions of overwritten objects (status files and the like rewritten during the runs) were not kept; the mirror holds the latest version of every object.

**2. The final copies of both hosts' data volumes** (`cloud-v1/{edge,cloud}/ebs-final/`), synced on 1 December 2026. Both hosts were started for about 25 minutes, and each copy was checked file for file against the host:
- **Edge:** 13,807 files, 376 MB. Holds every G2 v3 and G5 folder, the logs, the image-build and model-cache logs, and each container's log.
- **Cloud:** 41 files, 2.3 MB.
- **Left out:** the cloud's Q1 intermediates (880 BF16 feature tensors and 660 COCO images, 2.5 GB). The pinned model regenerates them, and their summaries are in `artifacts/g2v3-q1/` and the [Q1 record](../g2v3-lossy-codecs-20261124/README.md).

The model cache (3.6 GB, re-downloaded by the adapter's pinned download) and the hosts' `data/` folders (a copy of `cloud-v1/data/dataset`, which is in the mirror) were not copied either.

**3. The mirror tarball:** `artifacts/archive-g2v3-20261201/aws-s3-mirror-g2v3-20261201.tar.gz`.
- 219 MB, 50,981 entries;
- SHA-256 `b9109212…a308` ([hash file](aws-s3-mirror-g2v3-20261201.tar.gz.sha256)).

**4. The derived-data tarball:** `artifacts/archive-g2v3-20261201/derived-g2v3-20261201.tar.gz`.
- 60 MB, 2,511 entries;
- SHA-256 `a7e3e1b8…7c8c` ([hash file](derived-g2v3-20261201.tar.gz.sha256)).

It holds:
- `g2v3-r3/`: the G3 workspace, which includes:
  - the predictor partitions and the sealed validation targets;
  - the G4 evaluation profiles, fits, predictions and the r3-final refit;
  - the `g2v3-freeze` source extract.
- From `artifacts/`:
  - the final analysis, quality and figure working folders;
  - the G5 calibration;
  - the Q1 summaries;
  - the WR re-score, the edge-probe calibration and the rehearsal reports.

**About the sealed folders:** the 72 sealed validation-profile folders were opened (mode 700) only while the tarball was written, and were sealed again at mode 000 straight after. The tarball therefore records them at mode 700. To restore the original access rules after extracting, run this from the folder that holds `g2v3-r3/`:

```bash
(cd g2v3-r3 && xargs -a <path to>/sealed_dirs.txt chmod 000)
```

[sealed_dirs.txt](sealed_dirs.txt) lists the 72 folders.

## Restore test

Both tarballs were extracted to a temporary directory and checked:

| Check | Result |
| --- | --- |
| Main campaign archive `g2v3-campaign-20261127.tar.gz` | SHA-256 `5b2364d6…5ade`, as in the [campaign record](../g2v3-campaign-20261127/README.md) |
| G5 archive `g2v3-g5-20261128.tar.gz` | SHA-256 `8e938ad1…f925`, as in the [G5 record](../g2v3-g5-20261128/README.md) |
| Restored `g2v3-main-full/campaign/` (9,893 files) against `artifacts/g2v3-main/campaign/`, which every analysis read | identical (`diff -r`: 0 differences) |
| Restored `g5v3-full/campaign/` (2,335 files) against `artifacts/g5v3/campaign/` | identical |
| Sealed `validation_targets.jsonl` | SHA-256 `12e0e3f0…3119`, as pinned by the [r3 record](../g2v3-r3-20261127/README.md) |

## Cost ([cost.json](cost.json))

From Cost Explorer on 1 December 2026, before the teardown:

| Period | USD |
| --- | ---: |
| Usage, 1–23 November (the test run G2 v2+, its G5 and the earlier testbed work) | 59.54 |
| **Usage, 24–30 November (G2 v3: testbed setup and pilot, main campaign, G5)** | **52.41** |
| Tax, November | 15.67 |
| **November total** | **127.62** |

- **Where it went:** EC2 compute was 96% of the G2 v3 spend (USD 49.99). The rest was volumes and snapshots (1.64), the public IPv4 addresses (0.39), ECR (0.20) and S3 (0.16).
- **Against the plan:** under the testbed-setup estimate of USD 60–70, and the account stayed under the USD 165 stop, with no budget action triggered.
- **The days of the main campaign:** 26 and 27 November, at USD 22.86 and 20.53.
- **December:** today's charges were not yet in Cost Explorer: about 25 minutes of both hosts, one day of storage, and the 1.2 GB bucket download. They should come to under USD 2 before tax. Nothing accrues after the teardown.
- **P against today's figure:** the spend before the testbed setup, P = USD 67.88, was read on 25 November. Cost Explorer now gives USD 59.54 of usage plus USD 15.67 of tax for 1–23 November, so the two figures cover slightly different charges.

## Teardown

Each stack was destroyed through a reviewed `terraform plan -destroy`. The `prevent_destroy` protections and the `force_destroy`/`force_delete` flags were changed in the working tree only and reverted afterwards; no commit contains them.

| Stack | Resources destroyed |
| --- | --- |
| `environments/cloud-v1` | 45: both instances (and their root volumes), the VPC, subnet, route table and internet gateway, the S3 gateway endpoint, security groups and rules, node IAM roles and instance profiles, the CloudWatch log group and alarms, the SNS alert topic, the budget stop action and its role |
| `environments/cloud-retained` | 9: the artifact bucket with every object version, the ECR repository with its four images (about 4.1 GB each), the budget, both 20 GiB data volumes |
| `host-image` | 17: the Image Builder pipeline pieces, its IAM roles, the builder VPC |
| `bootstrap` | 5: the Terraform state bucket (its state moved to a local file first) |

Image Builder had created three things outside Terraform, deleted by hand:
- the distributed AMI `adaptive-vlm-host-1.1.0`;
- that AMI's snapshot;
- the log group `/aws/imagebuilder/adaptive-vlm-host`.

**Final check, us-east-1:** no instances, volumes, snapshots, AMIs, Elastic IPs, network interfaces, VPC endpoints, S3 buckets, ECR repositories, budgets, alarms, SNS topics, log groups, secrets, customer KMS keys, Image Builder images or project IAM roles remain. Only the account's default VPC is left, which AWS creates and which costs nothing. us-west-2, us-east-2 and eu-west-1 have no instances or volumes.

**What stays outside AWS:**
- the account itself and its sign-in setup, which the teardown did not touch;
- the Terraform lock files and configuration in `infra/terraform/`.

A new campaign starts from step 1 of the [AWS runbook](../../docs/runbooks/aws-campaign.md), with a fresh `bootstrap` state bucket and newly built images, which get new digests.

## Off-machine copy (to do by hand)

**Now essential: the AWS copy no longer exists.** Copy both tarballs and their hash files to storage off this workstation, for example an external disk or university storage:
- [aws-s3-mirror-g2v3-20261201.tar.gz.sha256](aws-s3-mirror-g2v3-20261201.tar.gz.sha256);
- [derived-g2v3-20261201.tar.gz.sha256](derived-g2v3-20261201.tar.gz.sha256).

The hash files name the tarballs without a folder, so verify the copy from the folder that holds all four files:

```bash
sha256sum -c aws-s3-mirror-g2v3-20261201.tar.gz.sha256 derived-g2v3-20261201.tar.gz.sha256
```

Copy the test run's tarballs as well, if you haven't yet; they are listed in its [archive record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/archive-20261121/README.md).

## Files

| File | Content |
| --- | --- |
| [bucket_receipt.json](bucket_receipt.json) | Per-prefix and total verification of the mirror |
| [cost.json](cost.json) | The Cost Explorer figures above |
| [sealed_dirs.txt](sealed_dirs.txt) | The 72 sealed validation-profile folders, relative to `g2v3-r3/` |
| `*.tar.gz.sha256` | The tarballs' hashes |
| [SHA256SUMS](SHA256SUMS) | Checksums |
