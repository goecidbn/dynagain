"""Minimal CFS v2 writer used to generate test files for ``dynagain.io``.

Writes only what the reader tests need: INT2 equally spaced channels, no
file or data-section variables, interleaved or contiguous channel data.
The layout matches files written by CED software (see ``tests/data``):
general header, channel headers, variable headers incl. system entries,
then per data section the channel data followed by its header, and the
pointer table at the end.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _pstr(text: str, size: int) -> bytes:
    raw = text.encode("cp1252", errors="replace")[: size - 2]
    return bytes([len(raw)]) + raw + b"\x00" * (size - 1 - len(raw))


def write_cfs(
    path: str | Path,
    sweeps: list[np.ndarray],
    dt: float,
    names: list[str],
    y_units: list[str],
    y_offsets: list[float] | None = None,
    x_units: str = "s",
    interleaved: bool = True,
    comment: str = "dynagain test file",
) -> list[np.ndarray]:
    """Write *sweeps* (each ``(n_points, n_channels)``, physical units) to *path*.

    Returns the stored values per sweep, i.e. what an exact reader must
    return: ``raw * y_scale + y_offset`` with the int16 raw counts and the
    float32 scale/offset actually written.
    """
    n_ch = len(names)
    offsets = [float(np.float32(o)) for o in (y_offsets or [0.0] * n_ch)]
    scales = []
    for c in range(n_ch):
        amp = max(float(np.max(np.abs(sw[:, c] - offsets[c]))) for sw in sweeps)
        scales.append(float(np.float32(amp / 32000.0 if amp > 0 else 1.0)))

    file_header_size = 178 + 48 * n_ch + 2 * 36
    ds_header_size = 30 + 24 * n_ch
    body = bytearray()
    pointers: list[int] = []
    stored: list[np.ndarray] = []
    pos = file_header_size
    prev = 0
    for sw in sweeps:
        n_pts = sw.shape[0]
        raw = np.empty((n_pts, n_ch), dtype="<i2")
        for c in range(n_ch):
            raw[:, c] = np.round((sw[:, c] - offsets[c]) / scales[c])
        stored.append(raw.astype(np.float64) * scales + offsets)
        if interleaved:
            block = raw.tobytes()
            first = [2 * c for c in range(n_ch)]
        else:
            block = b"".join(raw[:, c].tobytes() for c in range(n_ch))
            first = [2 * n_pts * c for c in range(n_ch)]
        data_pos = pos
        body += block
        pos += len(block)
        header = struct.pack("<iiiH16x", prev, data_pos, len(block), 0)
        for c in range(n_ch):
            header += struct.pack("<iiffff", first[c], n_pts, scales[c], offsets[c], dt, 0.0)
        assert len(header) == ds_header_size
        pointers.append(pos)
        prev = pos
        body += header
        pos += len(header)

    ptr_table = pos
    body += struct.pack(f"<{len(pointers)}i", *pointers)

    gen = b'CEDFILE"' + _pstr(Path(path).name[:12].upper(), 14)
    gen += struct.pack("<i", ptr_table + 4 * len(pointers))
    gen += b"12:00:00" + b"08/12/26"
    gen += struct.pack("<5h", n_ch, 0, 0, file_header_size, ds_header_size)
    gen += struct.pack("<iHH", prev, len(sweeps), 1)
    gen += _pstr(comment, 74) + struct.pack("<i", ptr_table) + b"\x00" * 40
    assert len(gen) == 178

    chans = b""
    for c in range(n_ch):
        spacing = 2 * n_ch if interleaved else 2
        chans += _pstr(names[c], 22) + _pstr(y_units[c], 10) + _pstr(x_units, 10)
        chans += struct.pack("<BBhh", 2, 0, spacing, 0)  # INT2, equally spaced

    system_var = _pstr("System", 22) + struct.pack("<H", 0) + _pstr("", 10) + struct.pack("<h", 0)
    header = gen + chans + system_var + system_var
    assert len(header) == file_header_size
    Path(path).write_bytes(header + bytes(body))
    return stored
