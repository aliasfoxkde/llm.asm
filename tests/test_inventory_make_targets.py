#!/usr/bin/env python3
"""Tests for inventory_make_targets.py deterministic Make-target classifier."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from inventory_make_targets import (
    classify,
    derive_purpose,
    device_gating,
    estimate_runtime,
    host_requirements,
    is_device_affecting,
    parse_makefile,
    parse_makefile_with_includes,
    side_effects,
)


class TestParseMakefile:
    def test_simple_rule(self):
        text = "foo: bar\n\t@echo hi\n"
        result = parse_makefile(text)
        assert "foo" in result
        assert result["foo"]["prereqs"] == "bar"
        assert result["foo"]["recipe"] == ["@echo hi"]

    def test_multiple_prereqs(self):
        text = "foo: bar baz qux\n\t@echo hi\n"
        result = parse_makefile(text)
        assert result["foo"]["prereqs"] == "bar baz qux"

    def test_assignment_skipped(self):
        text = "CC := gcc\nfoo: bar\n\t@echo hi\n"
        result = parse_makefile(text)
        assert "CC" not in result
        assert "foo" in result

    def test_comment_and_blank(self):
        text = "# comment\n\nfoo: bar\n\t@echo hi\n"
        result = parse_makefile(text)
        assert "foo" in result

    def test_duplicate_target_merges(self):
        text = "foo: bar\n\t@echo one\nfoo: baz\n\t@echo two\n"
        result = parse_makefile(text)
        assert result["foo"]["prereqs"] == "bar baz"
        assert result["foo"]["recipe"] == ["@echo one", "@echo two"]

    def test_no_recipe(self):
        text = "foo: bar\n"
        result = parse_makefile(text)
        assert result["foo"]["recipe"] == []

    def test_target_with_no_prereqs(self):
        text = "foo:\n\t@echo hi\n"
        result = parse_makefile(text)
        assert result["foo"]["prereqs"] == ""
        assert result["foo"]["recipe"] == ["@echo hi"]


class TestParseMakefileWithIncludes:
    def test_includes_fragment(self, tmp_path):
        main = tmp_path / "Makefile"
        frag = tmp_path / "frag.mk"
        main.write_text("include frag.mk\nfoo: bar\n\t@echo hi\n")
        frag.write_text("bar: baz\n\t@echo frag\n")
        result = parse_makefile_with_includes(main, base=tmp_path)
        assert "foo" in result
        assert "bar" in result

    def test_missing_fragment_ignored(self, tmp_path):
        main = tmp_path / "Makefile"
        main.write_text("include nonexistent.mk\nfoo: bar\n\t@echo hi\n")
        result = parse_makefile_with_includes(main, base=tmp_path)
        assert "foo" in result

    def test_circular_include_no_infinite_loop(self, tmp_path):
        main = tmp_path / "Makefile"
        frag = tmp_path / "frag.mk"
        main.write_text("include frag.mk\nfoo: bar\n\t@echo hi\n")
        frag.write_text("include Makefile\nbar: foo\n\t@echo frag\n")
        result = parse_makefile_with_includes(main, base=tmp_path)
        assert "foo" in result
        assert "bar" in result


class TestClassify:
    def test_hardware_only_gpu_name(self):
        assert classify("gpu-test", "", []) == "hardware-only"

    def test_hardware_only_cuda_recipe(self):
        assert classify("test-foo", "", ["nvidia-smi"]) == "hardware-only"

    def test_meta_target(self):
        assert classify("all", "", []) == "meta"
        assert classify("clean", "", []) == "meta"

    def test_prefix_build(self):
        assert classify("build-foo", "", []) == "source-build"

    def test_prefix_capture(self):
        assert classify("capture-foo", "", []) == "model-backed"

    def test_prefix_benchmark(self):
        assert classify("benchmark-foo", "", []) == "performance"

    def test_prefix_audit(self):
        assert classify("audit-foo", "", []) == "quality"

    def test_prefix_check(self):
        assert classify("check-foo", "", []) == "quality"

    def test_prefix_verify(self):
        assert classify("verify-foo", "", []) == "quality"

    def test_prefix_docs(self):
        assert classify("docs-foo", "", []) == "docs"

    def test_test_target_model_backed(self):
        assert classify("test-foo", "", ["qwen model"]) == "model-backed"

    def test_test_target_integration(self):
        assert classify("test-foo", "", ["inference runtime"]) == "integration"

    def test_test_target_unit_oracle(self):
        assert classify("test-foo", "", ["@echo hi"]) == "unit-oracle"

    def test_os_prefix(self):
        assert classify("os-foo", "", []) == "source-build"

    def test_train_prefix(self):
        assert classify("train-foo", "", []) == "source-build"

    def test_fallback_source_build(self):
        assert classify("random-target", "", []) == "source-build"

    def test_empty_cuda_visible_not_device(self):
        # Empty CUDA_VISIBLE_DEVICES= is CPU-only, not device-affecting.
        assert classify("test-foo", "", ["CUDA_VISIBLE_DEVICES= @echo hi"]) == "unit-oracle"

    def test_nonempty_cuda_visible_is_device(self):
        assert classify("test-foo", "", ["CUDA_VISIBLE_DEVICES=0 @echo hi"]) == "hardware-only"


class TestIsDeviceAffecting:
    def test_gpu_in_name(self):
        assert is_device_affecting("gpu-test", []) is True

    def test_cuda_in_name(self):
        assert is_device_affecting("cuda-test", []) is True

    def test_nvidia_smi_in_recipe(self):
        assert is_device_affecting("test-foo", ["nvidia-smi"]) is True

    def test_gpu_lock_in_recipe(self):
        assert is_device_affecting("test-foo", ["GPU_LOCK=/tmp/lock"]) is True

    def test_nvcc_in_recipe(self):
        assert is_device_affecting("test-foo", ["nvcc -o foo"]) is True

    def test_not_device(self):
        assert is_device_affecting("test-foo", ["@echo hi"]) is False

    def test_empty_cuda_visible_not_device(self):
        assert is_device_affecting("test-foo", ["CUDA_VISIBLE_DEVICES="]) is False


class TestDeviceGating:
    def test_not_device_returns_none(self):
        assert device_gating("test-foo", ["@echo hi"]) is None

    def test_gpu_lock_gating(self):
        result = device_gating("gpu-test", ["GPU_LOCK=/tmp/lock @echo hi"])
        assert "GPU lock" in result

    def test_cuda_visible_gating(self):
        result = device_gating("gpu-test", ["CUDA_VISIBLE_DEVICES=0 @echo hi"])
        assert "CUDA_VISIBLE_DEVICES" in result

    def test_nvidia_smi_gating(self):
        result = device_gating("gpu-test", ["nvidia-smi @echo hi"])
        assert "nvidia-smi" in result

    def test_ssh_gating(self):
        result = device_gating("gpu-test", ["ssh host @echo hi"])
        assert "SSH" in result

    def test_no_gates_detected(self):
        result = device_gating("gpu-test", ["@echo hi"])
        assert "gating not detected" in result


class TestHostRequirements:
    def test_nasm(self):
        assert "NASM assembler" in host_requirements(["nasm -f elf64 foo.asm"])

    def test_gpp(self):
        assert "C++ compiler (g++)" in host_requirements(["g++ -o foo foo.cpp"])

    def test_python3(self):
        assert "Python 3" in host_requirements(["python3 script.py"])

    def test_ssh(self):
        assert "SSH to a remote host" in host_requirements(["ssh host"])

    def test_nvidia_smi(self):
        assert "NVIDIA driver / GPU" in host_requirements(["nvidia-smi"])

    def test_flock(self):
        assert "file lock (flock)" in host_requirements(["flock /tmp/lock"])

    def test_no_signals(self):
        assert host_requirements(["@echo hi"]) == []


class TestSideEffects:
    def test_evidence(self):
        assert "writes evidence artifacts" in side_effects(["docs/history/evidence/foo"])

    def test_build(self):
        assert "writes build artifacts" in side_effects(["build/foo"])

    def test_gzip(self):
        assert "compresses artifacts" in side_effects(["gzip foo"])

    def test_rm(self):
        assert "deletes files" in side_effects(["rm foo"])

    def test_redirect(self):
        assert "redirects output to files" in side_effects(["> foo.txt"])

    def test_cmp(self):
        assert "compares against archived fixtures" in side_effects(["cmp foo bar"])

    def test_no_signals(self):
        assert side_effects(["@echo hi"]) == []


class TestDerivePurpose:
    def test_test_prefix(self):
        assert derive_purpose("test-foo-bar") == "Test foo bar"

    def test_benchmark_prefix(self):
        assert derive_purpose("benchmark-foo") == "Benchmark foo"

    def test_gpu_prefix(self):
        assert derive_purpose("gpu-test") == "GPU test"

    def test_docs_prefix(self):
        assert derive_purpose("docs-readme") == "Docs readme"

    def test_check_prefix(self):
        assert derive_purpose("check-lint") == "Check lint"

    def test_audit_prefix(self):
        assert derive_purpose("audit-security") == "Audit security"

    def test_build_prefix(self):
        assert derive_purpose("build-kernel") == "Build kernel"

    def test_verify_prefix(self):
        assert derive_purpose("verify-ref") == "Verify ref"

    def test_capture_prefix(self):
        assert derive_purpose("capture-model") == "Capture model"

    def test_unknown_prefix(self):
        assert derive_purpose("random-target") == "Random target"

    def test_single_word(self):
        assert derive_purpose("test") == "Test"


class TestEstimateRuntime:
    def test_meta_seconds(self):
        assert estimate_runtime("meta", []) == "seconds"

    def test_source_build(self):
        assert estimate_runtime("source-build", []) == "seconds-minutes"

    def test_unit_oracle(self):
        assert estimate_runtime("unit-oracle", []) == "seconds-minutes"

    def test_docs(self):
        assert estimate_runtime("docs", []) == "seconds"

    def test_quality(self):
        assert estimate_runtime("quality", []) == "seconds-minutes"

    def test_model_backed(self):
        assert estimate_runtime("model-backed", []) == "minutes"

    def test_integration(self):
        assert estimate_runtime("integration", []) == "minutes-tens of minutes"

    def test_hardware_only(self):
        assert estimate_runtime("hardware-only", []) == "minutes-hours (host-dependent)"

    def test_performance(self):
        assert estimate_runtime("performance", []) == "hours (sweep)"

    def test_qemu_emulation(self):
        assert (
            estimate_runtime("source-build", ["qemu-system-x86_64"])
            == "tens of minutes (emulation)"
        )

    def test_download(self):
        assert estimate_runtime("source-build", ["curl -O foo"]) == "seconds-minutes + download"

    def test_unknown_class(self):
        assert estimate_runtime("unknown", []) == "unknown"
