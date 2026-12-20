#!/usr/bin/env python3
"""Deterministic parsing and architecture-gate tests for gpu_inventory.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_inventory


class GpuInventoryTests(unittest.TestCase):
    def test_parses_nvidia_smi_rows(self) -> None:
        row = (
            "NVIDIA GeForce RTX 5060 Ti,GPU-a,00000000:01:00.0,0x2D0410DE,12.0,615.71.09,"
            "16311 MiB,15191 MiB,58,100 %,123.09 W,180.00 W,4,8,4,16"
        )
        parsed = gpu_inventory.parse_gpu_csv(row)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["compute_cap"], "12.0")
        self.assertEqual(gpu_inventory.pci_id(parsed[0]["pci.device_id"]), "10de:2d04")

    def test_parses_bar1_and_pci_link_fields(self) -> None:
        bar = """GPU 00000000:03:00.0
    BAR1 Memory Usage
        Total                                          : 16384 MiB
        Used                                           : 2 MiB
        Free                                           : 16382 MiB
"""
        links = """03:00.0 3D controller [0302]: NVIDIA Corporation [10de:1db1]
        LnkCap: Port #0, Speed 8GT/s, Width x16
        LnkSta: Speed 5GT/s, Width x16
"""
        self.assertEqual(gpu_inventory.parse_bar1(bar)["00000000:03:00.0"]["used"], "2 MiB")
        self.assertEqual(
            gpu_inventory.parse_sysfs_link(
                {
                    "max_link_speed": "8.0 GT/s PCIe",
                    "max_link_width": "16",
                    "current_link_speed": "5.0 GT/s PCIe",
                    "current_link_width": "16",
                }
            ),
            {
                "capability": {"speed": "8.0 GT/s PCIe", "width": "x16"},
                "negotiated": {"speed": "5.0 GT/s PCIe", "width": "x16"},
            },
        )
        self.assertEqual(
            gpu_inventory.parse_pci_link(links),
            {
                "capability": {"speed": "8GT/s", "width": "x16"},
                "negotiated": {"speed": "5GT/s", "width": "x16"},
            },
        )

    def test_gen_label_formats_generation_or_returns_none(self) -> None:
        self.assertEqual(gpu_inventory.gen_label("4"), "Gen4")
        self.assertEqual(gpu_inventory.gen_label(" 2 "), "Gen2")
        self.assertIsNone(gpu_inventory.gen_label("n/a"))
        self.assertIsNone(gpu_inventory.gen_label(""))

    def test_width_label_normalizes_width_or_returns_none(self) -> None:
        self.assertEqual(gpu_inventory.width_label("16"), "x16")
        self.assertEqual(gpu_inventory.width_label("x8"), "x8")
        self.assertEqual(gpu_inventory.width_label(" x16 "), "x16")
        self.assertIsNone(gpu_inventory.width_label(""))
        self.assertIsNone(gpu_inventory.width_label("N/A"))
        self.assertIsNone(gpu_inventory.width_label("n/a"))

    def test_reports_static_ptx_compatibility_without_claiming_execution(self) -> None:
        rows = [
            {
                "name": "RTX",
                "uuid": "GPU-a",
                "pci.bus_id": "00000000:01:00.0",
                "pci.device_id": "0x2D0410DE",
                "compute_cap": "12.0",
                "driver_version": "615.71.09",
                "memory.total": "16311 MiB",
                "memory.used": "15191 MiB",
                "temperature.gpu": "58",
                "utilization.gpu": "100 %",
                "power.draw": "123.09 W",
                "power.limit": "180.00 W",
                "pcie.link.gen.current": "4",
                "pcie.link.width.current": "8",
                "pcie.link.gen.max": "4",
                "pcie.link.width.max": "16",
            },
            {
                "name": "V100",
                "uuid": "GPU-b",
                "pci.bus_id": "00000000:03:00.0",
                "pci.device_id": "0x1DB110DE",
                "compute_cap": "7.0",
                "driver_version": "580.196.07",
                "memory.total": "16384 MiB",
                "memory.used": "0 MiB",
                "temperature.gpu": "43",
                "utilization.gpu": "0 %",
                "power.draw": "26.38 W",
                "power.limit": "150.00 W",
                "pcie.link.gen.current": "2",
                "pcie.link.width.current": "16",
                "pcie.link.gen.max": "2",
                "pcie.link.width.max": "16",
            },
        ]
        links = {
            "00000000:03:00.0": {
                "sysfs": gpu_inventory.parse_sysfs_link(
                    {
                        "max_link_speed": "8.0 GT/s PCIe",
                        "max_link_width": "16",
                        "current_link_speed": "5.0 GT/s PCIe",
                        "current_link_width": "16",
                    }
                )
            }
        }
        report = gpu_inventory.build_report(rows, {}, links, "host", "time")
        devices = report["devices"]
        self.assertTrue(devices[0]["architecture_eligible"])
        self.assertFalse(devices[1]["architecture_eligible"])
        self.assertEqual(devices[1]["pcie_nvidia_smi"]["current_width"], "x16")
        self.assertEqual(
            devices[0]["selected_backend"],
            "not selected; read-only diagnostics do not initialize CUDA",
        )
        self.assertIsNotNone(devices[0]["compatible_backend_candidate"])
        self.assertIsNone(devices[1]["compatible_backend_candidate"])
        self.assertIn("no module load", devices[1]["compatibility_basis"])
        self.assertEqual(devices[1]["pcie_links"]["sysfs"]["capability"]["width"], "x16")


if __name__ == "__main__":
    unittest.main()
