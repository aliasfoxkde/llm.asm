from __future__ import annotations

import unittest

from inventory_make_targets import (
    build_inventory,
    classify,
    device_gating,
    is_device_affecting,
    parse_makefile,
    parse_makefile_with_includes,
)


class ParseMakefileTests(unittest.TestCase):
    def test_rule_target_and_recipe(self) -> None:
        text = "foo: bar\n\tcmd1\n\tcmd2\n\nbaz:\n\tqux\n"
        targets = parse_makefile(text)
        self.assertEqual(targets["foo"]["prereqs"], "bar")
        self.assertEqual(targets["foo"]["recipe"], ["cmd1", "cmd2"])
        self.assertEqual(targets["baz"]["recipe"], ["qux"])

    def test_assignment_lines_are_not_targets(self) -> None:
        text = "VAR := value\nOTHER ?= x\nreal:\n\trun\n"
        targets = parse_makefile(text)
        self.assertNotIn("VAR", targets)
        self.assertNotIn("OTHER", targets)
        self.assertIn("real", targets)

    def test_duplicate_target_merges_recipes(self) -> None:
        text = "foo:\n\tfirst\n\nfoo:\n\tsecond\n"
        targets = parse_makefile(text)
        self.assertEqual(targets["foo"]["recipe"], ["first", "second"])


class ParseMakefileWithIncludesTests(unittest.TestCase):
    def test_include_fragment_targets_are_merged(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "make").mkdir()
            (root / "make" / "frag.mk").write_text("frag-target:\n\trun-frag\n")
            (root / "Makefile").write_text("include make/frag.mk\n\nmain-target:\n\trun-main\n")
            targets = parse_makefile_with_includes(root / "Makefile", base=root)
            self.assertIn("frag-target", targets)
            self.assertEqual(targets["frag-target"]["recipe"], ["run-frag"])
            self.assertIn("main-target", targets)

    def test_missing_fragment_is_ignored(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Makefile").write_text("include make/absent.mk\n\nmain-target:\n\trun\n")
            targets = parse_makefile_with_includes(root / "Makefile", base=root)
            self.assertIn("main-target", targets)


class ClassifyTests(unittest.TestCase):
    def test_hardware_only_by_name(self) -> None:
        self.assertEqual(classify("gpu-test", "", ["run"]), "hardware-only")
        self.assertEqual(classify("gpu-volta-smoke", "", ["run"]), "hardware-only")

    def test_empty_cuda_visible_devices_is_not_device(self) -> None:
        # A bare CUDA_VISIBLE_DEVICES= forces CPU-only; not device-affecting.
        recipe = ["CUDA_VISIBLE_DEVICES= taskset -c 0 bin model trace"]
        self.assertFalse(is_device_affecting("capture-inkling-layer0-attention", recipe))
        self.assertEqual(classify("capture-inkling-layer0-attention", "", recipe), "model-backed")

    def test_nonempty_cuda_visible_devices_is_device(self) -> None:
        recipe = ["flock -xn lock env CUDA_VISIBLE_DEVICES=GPU-abc python3 t.py"]
        self.assertTrue(is_device_affecting("gpu-test", recipe))
        self.assertEqual(classify("gpu-test", "", recipe), "hardware-only")

    def test_meta_targets(self) -> None:
        self.assertEqual(classify("all", "", ["inference"]), "meta")
        self.assertEqual(classify("inference", "", []), "meta")
        self.assertEqual(classify("clean", "", ["rm -rf build"]), "meta")

    def test_prefix_classes(self) -> None:
        self.assertEqual(classify("build-foo", "", ["nasm"]), "source-build")
        self.assertEqual(classify("capture-foo", "", ["run"]), "model-backed")
        self.assertEqual(classify("benchmark-foo", "", ["run"]), "performance")
        self.assertEqual(classify("audit-foo", "", ["run"]), "quality")
        self.assertEqual(classify("docs-check", "", ["python3"]), "docs")

    def test_test_target_subclassification(self) -> None:
        # Model-backed: references a model artifact.
        self.assertEqual(classify("test-inkling-norm", "", ["bin model.gguf"]), "model-backed")
        # Integration: wires the full runtime.
        self.assertEqual(classify("test-inference-safe", "", ["run binary"]), "integration")
        # Unit-oracle: plain numeric test.
        self.assertEqual(classify("test-math", "", ["python3 t.py"]), "unit-oracle")


class DeviceGatingTests(unittest.TestCase):
    def test_gpu_lock_and_pinning_detected(self) -> None:
        recipe = ["flock -xn lock env CUDA_VISIBLE_DEVICES=GPU-abc python3 t.py"]
        gating = device_gating("gpu-test", recipe)
        assert gating is not None
        self.assertIn("GPU lock", gating)
        self.assertIn("CUDA_VISIBLE_DEVICES pinning", gating)

    def test_non_device_target_has_no_gating(self) -> None:
        self.assertIsNone(device_gating("test-math", ["python3 t.py"]))

    def test_build_only_gpu_target_flagged_without_run_gating(self) -> None:
        # Compiles GPU code but does not run it: device-affecting, no run gate.
        gating = device_gating("gpu-volta", ["nasm gpu.asm"])
        assert gating is not None
        self.assertIn("device-affecting", gating)


class BuildInventoryTests(unittest.TestCase):
    def test_real_makefile_parses_and_classifies(self) -> None:
        inv = build_inventory()
        self.assertGreater(inv["total_targets"], 100)
        self.assertIn("hardware-only", inv["class_counts"])
        self.assertIn("unit-oracle", inv["class_counts"])
        # Every target has a class and the device flag is consistent.
        for row in inv["targets"]:
            self.assertIn(row["class"], inv["class_counts"])
            self.assertEqual(row["device_affecting"], row["class"] == "hardware-only")

    def test_known_targets_present(self) -> None:
        inv = build_inventory()
        names = {row["target"] for row in inv["targets"]}
        for expected in ("all", "test-math", "docs-check", "gpu-test", "inference"):
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
