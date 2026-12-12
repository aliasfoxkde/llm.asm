#!/usr/bin/env python3
"""
Emit a Programmatic-Dependent-Launch copy of the PTX kernels (for `make gpu-pdl`, sm_90+):
every kernel starts with griddepcontrol.wait (consume nothing before the previous kernel in
the stream has completed and its memory is visible) followed by griddepcontrol.launch_dependents
(let the next kernel be scheduled now). With launches flagged "programmatic stream
serialization", the next kernel's launch and block dispatch overlap the tail of the current one.

  PDL=1 python3 scripts/gen_t2_ptx.py > build/kernels_t2_pdl.inc
  python3 scripts/pdl_ptx.py shared/kernels.ptx build/kernels_t2_pdl.inc > build/gpu-pdl/kernels_pdl.ptx
(or just: make gpu-pdl)
"""

import re
import sys

DECL = re.compile(r"^\s*(\.reg|\.shared|\.local|//|$)")


def has_own_wait(lines, i):
    """kernel generated with PDL=1 already places its griddepcontrol after independent loads"""
    j = i + 1
    while j < len(lines) and not lines[j].startswith(".visible .entry"):
        if "griddepcontrol" in lines[j]:
            return True
        j += 1
    return False


out = []
for path in sys.argv[1:]:
    lines = open(path).read().split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith(".target"):
            ln = ".target sm_90"
        out.append(ln)
        if ln.startswith(".visible .entry") and not has_own_wait(lines, i):
            while not lines[i].rstrip().endswith("{"):  # parameter list
                i += 1
                out.append(lines[i])
            i += 1
            while i < len(lines) and DECL.match(lines[i]):
                out.append(lines[i])
                i += 1
            out.append("    griddepcontrol.wait;")
            out.append("    griddepcontrol.launch_dependents;")
            continue
        i += 1
print("\n".join(out))
