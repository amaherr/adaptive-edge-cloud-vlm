# ruff: noqa: E501
"""AWS deployment diagram of the testbed, built from the official AWS icons.

The AWS Architecture Icons package is not redistributed here: download it from
https://aws.amazon.com/architecture/icons/ and pass its unpacked folder. The
script inlines only the icons it uses into one SVG, with a light and a dark
colour scheme (``prefers-color-scheme``).

    python scripts/docs/aws_deployment_diagram.py --icons <unpacked package> \
        --output docs/figures/aws-deployment.svg
"""

from __future__ import annotations

import argparse
import re
from html import escape
from pathlib import Path

W, H = 1560, 1000
FONT = "'Amazon Ember', 'Helvetica Neue', Helvetica, Arial, sans-serif"

ICONS = {
    "cloud": "Architecture-Group-Icons_07312026/AWS-Cloud-logo_32.svg",
    "cloud_dark": "Architecture-Group-Icons_07312026/AWS-Cloud-logo_32_Dark.svg",
    "account": "Architecture-Group-Icons_07312026/AWS-Account_32.svg",
    "region": "Architecture-Group-Icons_07312026/Region_32.svg",
    "vpc": "Architecture-Group-Icons_07312026/Virtual-private-cloud-VPC_32.svg",
    "subnet": "Architecture-Group-Icons_07312026/Public-subnet_32.svg",
    "client": "Resource-Icons_07312026/Res_General-Icons/Res_48_Light/Res_Client_48_Light.svg",
    "client_dark": "Resource-Icons_07312026/Res_General-Icons/Res_48_Dark/Res_Client_48_Dark.svg",
    "ec2": "Resource-Icons_07312026/Res_Compute/Res_Amazon-EC2_Instance_48.svg",
    "ebs": "Resource-Icons_07312026/Res_Storage/Res_Amazon-Elastic-Block-Store_Volume-gp3_48.svg",
    "igw": "Resource-Icons_07312026/Res_Networking-Content-Delivery/Res_Amazon-VPC_Internet-Gateway_48.svg",
    "endpoint": "Resource-Icons_07312026/Res_Networking-Content-Delivery/Res_Amazon-VPC_Endpoints_48.svg",
    "bucket": "Resource-Icons_07312026/Res_Storage/Res_Amazon-Simple-Storage-Service_Bucket_48.svg",
    "ecr": "Architecture-Service-Icons_07312026/Arch_Containers/48/Arch_Amazon-Elastic-Container-Registry_48.svg",
    "cloudwatch": "Architecture-Service-Icons_07312026/Arch_Management-Tools/48/Arch_Amazon-CloudWatch_48.svg",
    "sns": "Architecture-Service-Icons_07312026/Arch_Application-Integration/48/Arch_Amazon-Simple-Notification-Service_48.svg",
    "ssm": "Architecture-Service-Icons_07312026/Arch_Management-Tools/48/Arch_AWS-Systems-Manager_48.svg",
    "imagebuilder": "Architecture-Service-Icons_07312026/Arch_Compute/48/Arch_Amazon-EC2-Image-Builder_48.svg",
    "budgets": "Architecture-Service-Icons_07312026/Arch_Cloud-Financial-Management/48/Arch_AWS-Budgets_48.svg",
    "iam": "Architecture-Service-Icons_07312026/Arch_Security-Identity/48/Arch_AWS-Identity-and-Access-Management_48.svg",
    "s3": "Architecture-Service-Icons_07312026/Arch_Storage/48/Arch_Amazon-Simple-Storage-Service_48.svg",
}

STYLE = f"""
<style>
  .canvas {{ fill: #ffffff; }}
  .t {{ font-family: {FONT}; fill: #16191f; font-size: 13px; }}
  .s {{ font-family: {FONT}; fill: #545b64; font-size: 11.5px; }}
  .b {{ font-weight: 700; }}
  .glabel {{ font-family: {FONT}; font-size: 14px; fill: #16191f; }}
  .line {{ stroke: #545b64; stroke-width: 1.6; fill: none; }}
  .dash {{ stroke-dasharray: 6 4; }}
  .g-cloud {{ stroke: #232f3e; }}
  .g-generic {{ stroke: #7d8998; }}
  .box {{ fill: #ffffff; stroke: #d5dbdb; }}
  .subnet-fill {{ fill: #f2f6e8; }}
  .sg-label {{ font-family: {FONT}; font-size: 12px; fill: #dd344c; }}
  .badge {{ fill: #0972d3; }}
  .badge-t {{ font-family: {FONT}; font-size: 14px; font-weight: 700; fill: #ffffff; }}
  .arrow {{ fill: #545b64; }}
  .dark-only {{ display: none; }}
  @media (prefers-color-scheme: dark) {{
    .canvas {{ fill: #0f1b2a; }}
    .t, .glabel {{ fill: #ffffff; }}
    .s {{ fill: #d1d5db; }}
    .line {{ stroke: #c6ccd2; }}
    .arrow {{ fill: #c6ccd2; }}
    .g-cloud {{ stroke: #ffffff; }}
    .box {{ fill: #16212f; stroke: #414d5c; }}
    .subnet-fill {{ fill: #1c2b16; }}
    .sg-label {{ fill: #ff7a8a; }}
    .badge {{ fill: #539fe5; }}
    .badge-t {{ fill: #0f1b2a; }}
    .light-only {{ display: none; }}
    .dark-only {{ display: inline; }}
  }}
</style>
"""


class Svg:
    def __init__(self, icons: Path) -> None:
        self.icons = icons
        self.parts: list[str] = []

    def icon(
        self, name: str, x: float, y: float, size: float = 48, cls: str = ""
    ) -> None:
        text = (self.icons / ICONS[name]).read_text(encoding="utf-8")
        view = re.search(r'viewBox="([^"]+)"', text)
        assert view, name
        inner = text[text.index(">", text.index("<svg")) + 1 : text.rindex("</svg>")]
        inner = re.sub(r"<title>.*?</title>", "", inner, flags=re.S)
        inner = re.sub(r'\s(id)="[^"]*"', "", inner)
        klass = f' class="{cls}"' if cls else ""
        self.parts.append(
            f'<svg x="{x}" y="{y}" width="{size}" height="{size}" viewBox="{view.group(1)}"{klass}>{inner.strip()}</svg>'
        )

    def text(
        self,
        x: float,
        y: float,
        lines: list[str],
        *,
        cls: str = "t",
        anchor: str = "middle",
        first_bold: bool = False,
        step: float = 15,
    ) -> None:
        for i, line in enumerate(lines):
            c = cls
            if i == 0 and first_bold:
                c = "t b"
            elif i > 0 and first_bold:
                c = "s"
            self.parts.append(
                f'<text x="{x}" y="{y + i * step}" text-anchor="{anchor}" class="{c}">{escape(line)}</text>'
            )

    def group(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        color: str | None,
        label: str,
        icon: str | None = None,
        dashed: bool = False,
        fill: str | None = None,
        cls: str = "",
        label_cls: str = "glabel",
    ) -> None:
        dash = ' stroke-dasharray="7 4"' if dashed else ""
        stroke = f' stroke="{color}"' if color else ""
        fill_attr = f' class="{fill} {cls}"' if fill else f' fill="none" class="{cls}"'
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}"{stroke} stroke-width="1.6"{dash}{fill_attr}/>'
        )
        tx = x + 8
        if icon:
            self.icon(icon, x, y, 32)
            tx = x + 40
        self.parts.append(
            f'<text x="{tx}" y="{y + 21}" class="{label_cls}">{escape(label)}</text>'
        )

    def path(
        self,
        points: list[tuple[float, float]],
        *,
        dashed: bool = False,
        start: bool = False,
        end: bool = True,
    ) -> None:
        d = "M" + " L".join(f"{px},{py}" for px, py in points)
        cls = "line dash" if dashed else "line"
        self.parts.append(f'<path d="{d}" class="{cls}"/>')
        if end:
            self._head(points[-2], points[-1])
        if start:
            self._head(points[1], points[0])

    def _head(self, a: tuple[float, float], b: tuple[float, float]) -> None:
        (ax, ay), (bx, by) = a, b
        if ax == bx:
            s = 1 if by > ay else -1
            pts = [(bx, by), (bx - 5, by - 9 * s), (bx + 5, by - 9 * s)]
        else:
            s = 1 if bx > ax else -1
            pts = [(bx, by), (bx - 9 * s, by - 5), (bx - 9 * s, by + 5)]
        self.parts.append(
            '<polygon class="arrow" points="'
            + " ".join(f"{px},{py}" for px, py in pts)
            + '"/>'
        )

    def badge(self, n: int, x: float, y: float) -> None:
        self.parts.append(
            f'<rect x="{x - 13}" y="{y - 13}" width="26" height="26" rx="4" class="badge"/>'
        )
        self.parts.append(
            f'<text x="{x}" y="{y + 5}" text-anchor="middle" class="badge-t">{n}</text>'
        )

    def render(self) -> str:
        body = "\n".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
            f'aria-labelledby="title desc"><title id="title">AWS deployment of the edge\u2013cloud testbed</title>'
            '<desc id="desc">Two GPU instances (edge g6f.2xlarge and cloud g6.xlarge) in one subnet of a VPC in us-east-1, '
            "managed through Systems Manager, with S3, ECR, CloudWatch, SNS, EC2 Image Builder, IAM and AWS Budgets. "
            "Numbered flows are explained in docs/infrastructure.md.</desc>"
            f'{STYLE}<rect class="canvas" x="0" y="0" width="{W}" height="{H}"/>\n{body}\n</svg>\n'
        )


def build(icons: Path) -> str:
    g = Svg(icons)

    # Workstation, outside AWS.
    g.group(
        20,
        360,
        205,
        250,
        color="#7d8998",
        label="Operator workstation",
        dashed=True,
        cls="g-generic",
    )
    g.icon("client", 98, 420, cls="light-only")
    g.icon("client_dark", 98, 420, cls="dark-only")
    g.text(
        122,
        492,
        [
            "AWS CLI login",
            "Terraform 1.10.5",
            "SsmRunner (Python)",
            "archive and analysis",
        ],
        cls="s",
    )

    # AWS Cloud and the account.
    g.parts.append(
        '<rect x="250" y="20" width="1290" height="960" fill="none" stroke-width="1.6" class="g-cloud"/>'
    )
    g.icon("cloud", 250, 20, 32, cls="light-only")
    g.icon("cloud_dark", 250, 20, 32, cls="dark-only")
    g.parts.append('<text x="290" y="41" class="glabel">AWS Cloud</text>')
    g.group(270, 70, 1250, 890, color="#e7157b", label="AWS account", icon="account")

    # Global services, inside the account and outside the region.
    g.icon("budgets", 300, 118)
    g.text(
        360,
        132,
        ["AWS Budgets", "USD 180 · alerts at 60, 110, 150", "stop action at USD 165"],
        anchor="start",
        first_bold=True,
    )
    g.icon("iam", 640, 118)
    g.text(
        700,
        132,
        ["IAM", "one role per host · SSM, ECR,", "own S3 prefix, CloudWatch"],
        anchor="start",
        first_bold=True,
    )

    # Region.
    g.group(
        290,
        225,
        1210,
        715,
        color="#00a4a6",
        label="Region us-east-1",
        icon="region",
        dashed=True,
    )

    # Left column: provisioning and control.
    g.icon("bucket", 346, 286)
    g.text(370, 352, ["Terraform state", "S3, versioned"], first_bold=True)
    g.icon("ssm", 346, 470)
    g.text(370, 536, ["Systems Manager", "Run Command"], first_bold=True)
    g.icon("imagebuilder", 346, 690)
    g.text(
        370,
        756,
        [
            "EC2 Image Builder",
            "host AMI: Ubuntu 22.04,",
            "GRID 580.159.03, Docker,",
            "NVIDIA toolkit",
        ],
        first_bold=True,
    )

    # VPC, AZ, subnet.
    g.group(520, 290, 640, 630, color="#8c4fff", label="VPC 10.42.0.0/16", icon="vpc")
    g.group(
        545,
        345,
        590,
        555,
        color="#147eba",
        label="Availability Zone us-east-1d",
        dashed=True,
    )
    g.group(
        565,
        385,
        550,
        495,
        color="#7aa116",
        label="Subnet 10.42.1.0/24",
        icon="subnet",
        fill="subnet-fill",
    )

    # Internet gateway on the VPC border, S3 gateway endpoint on the right border.
    g.icon("igw", 876, 266)
    g.text(
        932,
        260,
        ["Internet gateway", "outbound HTTPS only"],
        anchor="start",
        first_bold=True,
        step=14,
    )
    g.icon("endpoint", 1136, 586)
    g.text(1192, 636, ["S3 gateway endpoint"], anchor="start", cls="s")

    # Security groups and instances.
    for x, title, lines, ip in (
        (
            590,
            "Edge · g6f.2xlarge",
            ["¼ NVIDIA L4 vGPU, 6 GiB", "8 vCPU · 32 GiB"],
            "10.42.1.10",
        ),
        (
            880,
            "Cloud · g6.xlarge",
            ["NVIDIA L4, 24 GiB", "4 vCPU · 16 GiB"],
            "10.42.1.20",
        ),
    ):
        g.parts.append(
            f'<rect x="{x}" y="440" width="210" height="420" fill="none" stroke="#dd344c" stroke-width="1.4" stroke-dasharray="6 4"/>'
        )
        g.parts.append(
            f'<text x="{x + 8}" y="458" class="sg-label">Security group</text>'
        )
        cx = x + 105
        g.icon("ec2", cx - 24, 470)
        g.text(cx, 536, [title, *lines, ip], first_bold=True)
    containers = {
        590: [
            "Orchestrator container",
            "campaign supervisor",
            "tc netem shaping",
            "resident edge model",
            "edge GPU load (L1)",
        ],
        880: [
            "Inference containers",
            "adaptive-server :5050",
            "iperf3 :5051 · echo :5052",
            "cloud load (C2, C3)",
            "tenant load (Q)",
        ],
    }
    for x, lines in containers.items():
        g.parts.append(
            f'<rect x="{x + 15}" y="610" width="180" height="96" rx="4" class="box"/>'
        )
        g.text(x + 105, 630, lines, first_bold=True)
        g.icon("ebs", x + 81, 740)
        g.text(
            x + 105,
            806,
            ["Data volume", "gp3 · 20 GiB · encrypted", "models, data, artifacts"],
            first_bold=True,
        )

    # Right column: data and telemetry.
    g.icon("ecr", 1286, 306)
    g.text(
        1310, 372, ["Amazon ECR", "immutable tags,", "run by digest"], first_bold=True
    )
    g.icon("cloudwatch", 1286, 456)
    g.text(1310, 522, ["CloudWatch", "metrics · logs · alarms"], first_bold=True)
    g.icon("sns", 1420, 456)
    g.text(1444, 522, ["Amazon SNS", "email alerts"], first_bold=True)
    g.icon("s3", 1400, 586)
    g.text(
        1424,
        652,
        ["Artifact bucket", "versioned · SSE-S3", "TLS-only policy"],
        first_bold=True,
    )

    # Flows.
    g.path([(225, 420), (300, 420), (300, 310), (344, 310)])  # 1 Terraform
    g.badge(1, 262, 420)
    g.path([(394, 714), (480, 714), (480, 660), (588, 660)], dashed=True)  # 2 AMI
    g.badge(2, 480, 690)
    g.path([(225, 494), (344, 494)])  # 3 workstation -> SSM
    g.path(
        [(396, 494), (588, 494)], start=True
    )  # 3 SSM <-> edge (edge commands the cloud through SSM)
    g.badge(3, 492, 476)
    g.path(
        [(900, 266), (900, 238), (1250, 238), (1250, 330), (1284, 330)]
    )  # 4 ECR via IGW
    g.badge(4, 1110, 238)
    g.path([(800, 520), (878, 520)])  # 5 experiment traffic
    g.badge(5, 840, 498)
    g.parts.append('<text x="840" y="540" text-anchor="middle" class="s">TCP</text>')
    g.parts.append(
        '<text x="840" y="554" text-anchor="middle" class="s">5050\u20135052</text>'
    )
    g.path([(1115, 610), (1134, 610)], end=False)  # 6 S3 through the gateway endpoint
    g.path([(1186, 610), (1398, 610)])
    g.badge(6, 1300, 590)
    g.path([(1250, 330), (1250, 480), (1284, 480)])  # 7 CloudWatch via IGW
    g.path([(1336, 480), (1418, 480)])
    g.badge(7, 1377, 460)
    g.path(
        [(348, 166), (348, 200), (775, 200), (775, 438)], dashed=True
    )  # 8 budget stop
    g.badge(8, 520, 200)

    return g.render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--icons",
        type=Path,
        required=True,
        help="unpacked AWS Architecture Icons package",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build(args.icons), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
