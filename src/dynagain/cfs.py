"""Reader for CFS files (CED Filing System), the format of CED Signal.

Depends only on numpy and the standard library. :func:`read_cfs`
returns every channel of every data section in the units stored in the file;
:func:`dynagain.io.load_cfs` builds on it to return voltage/current sweeps in
SI units for the dynamic-gain pipeline.

The module has no other dynagain dependency so that it can later be moved to
its own package (or contributed to Neo as a CFS RawIO).
"""

from __future__ import annotations

import struct
from itertools import pairwise
from pathlib import Path

import numpy as np

# File layout (all little endian, CFS version 2):
#
#   general header      178 B   id 'CEDFILE"', counts, comment, pointer-table offset
#   channel headers      48 B   per channel: name, units, data type/kind, byte spacing
#   variable headers     36 B   (n_file_vars + 1) + (n_ds_vars + 1), the extra
#                               "system" entry marks the end of each variable area
#   file variable area
#   data sections               anywhere in the file, located via the pointer table;
#                               each has a 30 B header, 24 B per channel
#                               (first byte, points, y scale/offset, x increment/offset)
#                               and its own variable area
#   pointer table               int32 offset of every data-section header
#
# Physical values follow the CED convention ``value = raw * y_scale + y_offset``.
#
# Why a reader of our own (evaluated 2026-12): pythonCFS fails on sections with
# more than 65 535 points and applies y_offset before y_scale; biosig (and the
# cfs2mat wrapper) reads correctly but needs the system library libbiosig,
# concatenates all sweeps and cannot open files whose channels are sampled at
# different rates. Both served as references: on the test files this reader
# matches biosig bit for bit and pythonCFS wherever pythonCFS works.

_CFS_ID = b'CEDFILE"'
_CFS_GEN_HEADER = 178
_CFS_CHAN_HEADER = 48
_CFS_VAR_HEADER = 36
_CFS_DS_HEADER = 30
_CFS_DS_CHAN_HEADER = 24

#: CFS data type code -> numpy dtype (7 = LSTR, used for variables only).
_CFS_DTYPES = {0: "i1", 1: "u1", 2: "<i2", 3: "<u2", 4: "<i4", 5: "<f4", 6: "<f8"}
_CFS_LSTR = 7
_CFS_KINDS = {0: "equalspaced", 1: "matrix", 2: "subsidiary"}


def _cfs_text(raw: bytes) -> str:
    return raw.decode("cp1252", errors="replace").rstrip("\x00").strip()


def _cfs_pstr(buf: bytes, offset: int, size: int) -> str:
    """Read a Pascal string (length byte + characters) from a fixed-size field."""
    n = min(buf[offset], size - 1)
    return _cfs_text(buf[offset + 1 : offset + 1 + n])


def _cfs_variables(buf: bytes, headers: list[dict], area: int) -> list[dict]:
    """Decode the variables described by *headers* from the area at *area*.

    *headers* includes the trailing system entry, whose offset is the size
    of the area and bounds the last (string) variable.
    """
    out = []
    for hdr, nxt in pairwise(headers):
        pos = area + hdr["offset"]
        vtype = hdr["type"]
        if vtype in _CFS_DTYPES:
            value = np.frombuffer(buf, dtype=_CFS_DTYPES[vtype], count=1, offset=pos)[0].item()
        elif vtype == _CFS_LSTR:
            size = max(nxt["offset"] - hdr["offset"], 1)
            value = _cfs_pstr(buf, pos, size)
        else:
            value = None
        out.append({"description": hdr["description"], "units": hdr["units"], "value": value})
    return out


def read_cfs(filepath: str | Path) -> dict:
    """Read the complete contents of a CFS file.

    Low-level reader that returns every channel of every data section in the
    units stored in the file. Most users want :func:`dynagain.io.load_cfs`, which picks
    the voltage and current channels and converts them to SI units.

    Only equally spaced (and subsidiary) channels are read. Matrix channels
    (markers) are listed in ``channels`` but their ``data`` is ``None``.

    Args:
        filepath: Path to the ``.cfs`` file.

    Returns:
        dict with keys:

        - ``time``, ``date``, ``comment`` – file creation info.
        - ``channels`` – list of dicts with ``name``, ``y_units``,
          ``x_units``, ``dtype`` and ``kind``.
        - ``file_variables`` – list of dicts with ``description``,
          ``units`` and ``value``.
        - ``sections`` – one dict per data section (sweep / frame) with
          ``flags``, ``variables`` (as above) and ``channels``: a list with
          one dict per channel holding ``data`` (float64 array in
          ``y_units`` or ``None``), ``n_points``, ``y_scale``,
          ``y_offset``, ``x_increment`` and ``x_offset``.

    Raises:
        ValueError: If the file is not a CFS v2 file or is truncated.
    """
    buf = Path(filepath).read_bytes()
    if len(buf) < _CFS_GEN_HEADER or buf[:8] != _CFS_ID:
        raise ValueError(f"{filepath} is not a CFS (version 2) file")

    n_chan, n_fvar, n_dsvar = struct.unpack_from("<3h", buf, 42)
    (n_sections,) = struct.unpack_from("<H", buf, 56)
    (ptr_table,) = struct.unpack_from("<i", buf, 134)

    channels = []
    for k in range(n_chan):
        p = _CFS_GEN_HEADER + k * _CFS_CHAN_HEADER
        dtype_code, kind_code, spacing = struct.unpack_from("<BBh", buf, p + 42)
        channels.append(
            {
                "name": _cfs_pstr(buf, p, 22),
                "y_units": _cfs_pstr(buf, p + 22, 10),
                "x_units": _cfs_pstr(buf, p + 32, 10),
                "dtype": _CFS_DTYPES.get(dtype_code),
                "kind": _CFS_KINDS.get(kind_code, str(kind_code)),
                "_spacing": spacing,
            }
        )

    var_hdr_start = _CFS_GEN_HEADER + n_chan * _CFS_CHAN_HEADER
    var_headers = []
    for k in range(n_fvar + n_dsvar + 2):
        p = var_hdr_start + k * _CFS_VAR_HEADER
        (vtype,) = struct.unpack_from("<B", buf, p + 22)
        (offset,) = struct.unpack_from("<H", buf, p + 34)
        var_headers.append(
            {
                "description": _cfs_pstr(buf, p, 22),
                "type": vtype,
                "units": _cfs_pstr(buf, p + 24, 10),
                "offset": offset,
            }
        )
    file_var_headers = var_headers[: n_fvar + 1]
    ds_var_headers = var_headers[n_fvar + 1 :]
    file_var_area = var_hdr_start + len(var_headers) * _CFS_VAR_HEADER

    if ptr_table + 4 * n_sections > len(buf):
        raise ValueError(f"{filepath}: pointer table lies beyond end of file (truncated?)")
    section_offsets = struct.unpack_from(f"<{n_sections}i", buf, ptr_table)

    sections = []
    for ds_pos in section_offsets:
        data_start, _data_size, flags = struct.unpack_from("<iiH", buf, ds_pos + 4)
        sec_channels = []
        for k, ch in enumerate(channels):
            p = ds_pos + _CFS_DS_HEADER + k * _CFS_DS_CHAN_HEADER
            first, n_points, y_scale, y_offset, x_inc, x_off = struct.unpack_from(
                "<iiffff", buf, p
            )
            data = None
            if ch["dtype"] is not None and ch["kind"] != "matrix" and n_points > 0:
                dt = np.dtype(ch["dtype"])
                stride = max(ch["_spacing"], dt.itemsize)
                start = data_start + first
                if start + (n_points - 1) * stride + dt.itemsize > len(buf):
                    raise ValueError(
                        f"{filepath}: data of channel {k} in section "
                        f"{len(sections)} lies beyond end of file (truncated?)"
                    )
                raw = np.ndarray((n_points,), dtype=dt, buffer=buf, offset=start,
                                 strides=(stride,))
                data = raw.astype(np.float64) * float(y_scale) + float(y_offset)
            sec_channels.append(
                {
                    "data": data,
                    "n_points": n_points,
                    "y_scale": float(y_scale),
                    "y_offset": float(y_offset),
                    # stored as float32: recover the intended decimal (5e-05, not 4.99999987e-05)
                    "x_increment": float(str(np.float32(x_inc))),
                    "x_offset": float(str(np.float32(x_off))),
                }
            )
        ds_var_area = ds_pos + _CFS_DS_HEADER + n_chan * _CFS_DS_CHAN_HEADER
        sections.append(
            {
                "flags": flags,
                "variables": _cfs_variables(buf, ds_var_headers, ds_var_area),
                "channels": sec_channels,
            }
        )

    for ch in channels:
        del ch["_spacing"]

    return {
        "time": _cfs_text(buf[26:34]),
        "date": _cfs_text(buf[34:42]),
        "comment": _cfs_pstr(buf, 60, 74),
        "channels": channels,
        "file_variables": _cfs_variables(buf, file_var_headers, file_var_area),
        "sections": sections,
    }
