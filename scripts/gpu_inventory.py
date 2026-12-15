#!/usr/bin/env python3
"""Collect a read-only machine-readable NVIDIA device and PTX compatibility report.

Run on the target Linux host. The script holds ~/LLM/.gpu.lock exclusively while
querying nvidia-smi and lspci; it does not create a CUDA context or load kernels.
"""

from __future__ import annotations

import csv
import fcntl
import json
import re
import socket
import subprocess
from datetime import datetime
from pathlib import Path

PTX_TARGET = 80
PTX_ISA = "8.0"
FIELDS = (
    "name,uuid,pci.bus_id,pci.device_id,compute_cap,driver_version,"
    "memory.total,memory.used,temperature.gpu,utilization.gpu,power.draw,"
    "power.limit,pcie.link.gen.current,pcie.link.width.current,"
    "pcie.link.gen.max,pcie.link.width.max"
)
CSV_FIELDS = FIELDS.split(",")


def parse_gpu_csv(output: str) -> list[dict[str, str]]:
    rows = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != len(CSV_FIELDS):
            raise ValueError(f"expected {len(CSV_FIELDS)} nvidia-smi fields, got {len(row)}")
        rows.append(dict(zip(CSV_FIELDS, (value.strip() for value in row), strict=True)))
    return rows


def parse_bar1(output: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    blocks = re.finditer(r"^GPU\s+(\S+)([\s\S]*?)(?=^GPU\s+|\Z)", output, re.M)
    for block in blocks:
        values = re.search(
            r"BAR1 Memory Usage\s+Total\s*:\s*([^\n]+)\n\s*Used\s*:\s*([^\n]+)\n\s*Free\s*:\s*([^\n]+)",
            block.group(2),
        )
        if values:
            result[block.group(1).lower()] = {
                "total": values.group(1).strip(),
                "used": values.group(2).strip(),
                "free": values.group(3).strip(),
            }
    return result


def parse_pci_link(output: str) -> dict[str, str | None]:
    def read(label: str) -> dict[str, str] | None:
        match = re.search(rf"{label}:.*?Speed\s+([^,]+),\s+Width\s+(\S+)", output)
        if not match:
            return None
        return {"speed": match.group(1), "width": match.group(2)}

    return {"capability": read("LnkCap"), "negotiated": read("LnkSta")}  # type: ignore[dict-item]


def parse_sysfs_link(values: dict[str, str]) -> dict[str, dict[str, str] | None]:
    def read(speed_key: str, width_key: str) -> dict[str, str] | None:
        speed = values.get(speed_key, "").strip()
        width = values.get(width_key, "").strip()
        if not speed or not width:
            return None
        return {"speed": speed, "width": f"x{width}"}

    return {
        "capability": read("max_link_speed", "max_link_width"),
        "negotiated": read("current_link_speed", "current_link_width"),
    }


def sysfs_link(
    bdf: str, root: Path = Path("/sys/bus/pci/devices")
) -> dict[str, dict[str, str] | None]:
    _, bus, device = bdf.split(":", 2)
    normalized = f"0000:{bus}:{device}"
    values = {}
    for name in ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width"):
        try:
            values[name] = (root / normalized / name).read_text(encoding="ascii").strip()
        except OSError:
            pass
    return parse_sysfs_link(values)


def pci_id(raw: str) -> str | None:
    match = re.fullmatch(r"0x([0-9a-fA-F]{4})([0-9a-fA-F]{4})", raw.strip())
    return f"{match.group(2).lower()}:{match.group(1).lower()}" if match else None


def gen_label(raw: str) -> str | None:
    try:
        return f"Gen{int(raw.strip())}"
    except ValueError:
        return None


def width_label(raw: str) -> str | None:
    value = raw.strip()
    if not value or value.upper() == "N/A":
        return None
    return value if value.startswith("x") else f"x{value}"


def build_report(
    rows: list[dict[str, str]],
    bar1: dict[str, dict[str, str]],
    pci_links: dict[str, dict[str, str | None]],
    host: str,
    observed_at: str,
) -> dict[str, object]:
    devices = []
    for row in rows:
        cc_text = row["compute_cap"].strip()
        try:
            cc = float(cc_text)
        except ValueError:
            cc = None
        bdf = row["pci.bus_id"].strip().lower()
        smi_link = {
            "current_generation": gen_label(row["pcie.link.gen.current"]),
            "current_width": width_label(row["pcie.link.width.current"]),
            "reported_max_generation": gen_label(row["pcie.link.gen.max"]),
            "reported_max_width": width_label(row["pcie.link.width.max"]),
        }
        links = pci_links.get(bdf, {})
        devices.append(
            {
                "name": row["name"].strip(),
                "uuid": row["uuid"].strip(),
                "pci_bdf": bdf,
                "pci_id": pci_id(row["pci.device_id"]),
                "compute_capability": cc_text,
                "driver_version": row["driver_version"].strip(),
                "memory_total": row["memory.total"].strip(),
                "memory_used": row["memory.used"].strip(),
                "temperature_c": row["temperature.gpu"].strip(),
                "utilization": row["utilization.gpu"].strip(),
                "power_draw": row["power.draw"].strip(),
                "power_limit": row["power.limit"].strip(),
                "pcie_nvidia_smi": smi_link,
                "pcie_links": links,
                "bar1": bar1.get(bdf, {}),
                "selected_backend": "not selected; read-only diagnostics do not initialize CUDA",
                "compatible_backend_candidate": (
                    f"CUDA Driver PTX ISA {PTX_ISA}, target sm_{PTX_TARGET}"
                    if cc is not None and cc >= PTX_TARGET / 10
                    else None
                ),
                "architecture_eligible": cc is not None and cc >= PTX_TARGET / 10,
                "compatibility_basis": "static compute-capability check only; no module load",
            }
        )
    return {
        "host": host,
        "observed_at": observed_at,
        "collection": "read-only; nvidia-smi, lspci, and PCI sysfs only; no CUDA context, module load, or kernel launch",
        "lock": "exclusive ~/LLM/.gpu.lock held during collection",
        "devices": devices,
    }


def run(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout


def collect() -> dict[str, object]:
    rows = parse_gpu_csv(run(["nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader"]))
    bar1 = parse_bar1(run(["nvidia-smi", "-q", "-d", "MEMORY"]))
    pci_links = {}
    for row in rows:
        bdf = row["pci.bus_id"].strip().lower()
        _domain, bus, device = bdf.split(":")
        short_bdf = f"{bus}:{device}"
        pci_links[bdf] = {
            "lspci": parse_pci_link(run(["lspci", "-nn", "-vv", "-s", short_bdf])),
            "sysfs": sysfs_link(bdf),
        }
    return build_report(
        rows,
        bar1,
        pci_links,  # type: ignore[arg-type]
        socket.gethostname(),
        datetime.now().astimezone().isoformat(timespec="seconds"),
    )


def main() -> None:
    lock_path = Path.home() / "LLM" / ".gpu.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        print(json.dumps(collect(), indent=2))


if __name__ == "__main__":
    main()
