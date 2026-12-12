#!/usr/bin/env python3
"""JIT-load the Volta module and resolve every host backend export."""

import ctypes as C
import sys

from test_volta_matvec_t2q import GPU, chk, cu


HOST_EXPORTS = (
    "embed",
    "rmsnorm",
    "matvec_q8",
    "qk_rope",
    "attn_part_g",
    "attn_combine",
    "silu_mul",
    "q8_to_t2",
    "matvec_t2q",
    "embed_t2",
    "argmax",
    "rmsnorm_q",
    "silu_q",
    "attn_combine_q",
    "attn_part_g16",
    "advance",
    "matmul_t2q",
    "attn_prefill",
    "quant_q",
    "kv_quant8",
    "attn_dec8",
    "attn_prefill8",
    "matmul_t2q",
    "attn_prefill",
    "attn_prefill8",
    "matmul_t2q",
    "sample_tp",
)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_volta_module.py <volta-kernels.ptx>")
    gpu = GPU(sys.argv[1], "embed")
    for name in dict.fromkeys(HOST_EXPORTS):
        function = C.c_void_p()
        chk(cu.cuModuleGetFunction(C.byref(function), gpu.module, name.encode()), f"resolve {name}")
    print(f"PASS: JIT loaded Volta module and resolved {len(set(HOST_EXPORTS))} host exports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
