"""Pure row repacking from GGML interleaved Q8_0 to project split-row Q8_0."""

from __future__ import annotations


def repack_q8_0_split_rows(payload: bytes, rows: int, columns: int) -> bytes:
    """Preserve Q8 codes/scales while changing only their byte arrangement.

    Input blocks are ``[fp16 scale][32 signed codes]``. Output rows are
    ``[all signed codes][all fp16 scales]``, matching `.asmbin` v2 Q8 rows.
    """
    if rows <= 0 or columns <= 0:
        raise ValueError("rows and columns must be positive")
    if columns % 32:
        raise ValueError("Q8_0 row width must be divisible by 32")
    blocks_per_row = columns // 32
    expected = rows * blocks_per_row * 34
    if len(payload) != expected:
        raise ValueError("Q8_0 payload length does not match matrix shape")

    out = bytearray()
    source_offset = 0
    for _row in range(rows):
        qrow = bytearray()
        scales = bytearray()
        for _block in range(blocks_per_row):
            scales.extend(payload[source_offset : source_offset + 2])
            qrow.extend(payload[source_offset + 2 : source_offset + 34])
            source_offset += 34
        out.extend(qrow)
        out.extend(scales)
    return bytes(out)
