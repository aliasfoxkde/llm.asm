#!/usr/bin/env python3
"""Check Volta KV8/KV16 variants reuse the guarded CC7 host route."""

from pathlib import Path

MAKEFILE = Path("Makefile").read_text(encoding="utf-8") + Path("make/gpu.mk").read_text(
    encoding="utf-8"
)


def target_block(target: str) -> str:
    marker = f"{target}:"
    start = MAKEFILE.find(marker)
    if start < 0:
        raise SystemExit(f"missing Make target {target}")
    end = MAKEFILE.find("\n\n", start)
    return MAKEFILE[start:] if end < 0 else MAKEFILE[start:end]


def main() -> None:
    for variant, define in (("kv8", "-DKV8"), ("kv16", "-DKV16")):
        obj = f"GPU_VOLTA_{variant.upper()}_GPU_OBJ"
        binary_target = f"GPU_VOLTA_{variant.upper()}_TARGET"
        obj_path = f"$({obj})"
        if obj_path not in MAKEFILE:
            raise SystemExit(f"missing {variant} Volta object variable")
        if define not in MAKEFILE:
            raise SystemExit(f"missing {define} build define")
        if binary_target not in MAKEFILE:
            raise SystemExit(f"missing {variant} Volta binary target variable")
        recipe = target_block(f"$({obj})")
        if define not in recipe or "$(GPU_VOLTA_AFLAGS)" not in recipe:
            raise SystemExit(f"{variant} variant does not use the guarded Volta build flags")
        if "kernels_volta.ptx" not in recipe:
            raise SystemExit(f"{variant} variant is not tied to the CC7 PTX module")
        if f"gpu-volta-{variant}:" not in MAKEFILE:
            raise SystemExit(f"missing public gpu-volta-{variant} target")
    print("Volta KV8/KV16 targets use separate KV defines and the CC7 host/module flags")


if __name__ == "__main__":
    main()
