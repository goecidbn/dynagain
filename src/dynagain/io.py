"""Data I/O for loading electrophysiology recordings.

Supports ABF files via pyabf (optional dependency) and CFS files written by
CED Signal (via :mod:`dynagain.cfs`, pure numpy, no extra dependency).
"""

from __future__ import annotations

import warnings
from collections.abc import Container
from pathlib import Path

import numpy as np

from dynagain.cfs import read_cfs


def _read_epochs(abf) -> list[dict]:
    """Extract the epoch table from a pyabf ABF object.

    Returns a list of dicts, one per epoch, with keys ``type``, ``p1``
    (first sample index), ``p2`` (one-past-last sample index), and
    ``level``.
    """
    epochs = []
    for i in range(len(abf.sweepEpochs.p1s)):
        epochs.append(
            {
                "type": abf.sweepEpochs.types[i],
                "p1": int(abf.sweepEpochs.p1s[i]),
                "p2": int(abf.sweepEpochs.p2s[i]),
                "level": float(abf.sweepEpochs.levels[i]),
            }
        )
    return epochs


def load_abf(
    filepath: str | Path,
    stimulus_epoch: int | None = None,
    trim_holding: bool = True,
    stimulus_file_folder: str | Path | None = None,
) -> dict:
    """Load an ABF file and return voltage/current traces.

    Args:
        filepath: Path to the ABF file.
        stimulus_epoch: If given, crop every sweep to the sample range of
            the epoch with this index (0-based).  For instance, if the ABF
            protocol has a holding epoch 0 followed by the stimulus in
            epochs 1–3, pass ``stimulus_epoch=1`` to discard the leading
            holding period.  The epoch table is included in the returned
            dict regardless of this parameter.
        trim_holding: If ``True`` (default) and *stimulus_epoch* is set,
            also remove the trailing holding period by detecting where the
            current stimulus ends.  Uses the DAC command waveform if the
            external stimulus file is available (see *stimulus_file_folder*),
            otherwise falls back to
            :func:`detect_stimulus_region`.
        stimulus_file_folder: Optional path to a folder containing the
            external stimulus waveform ABF file referenced by the protocol.
            If provided, pyabf can reconstruct the full DAC command and
            trim with sample-level accuracy.

    Returns:
        dict with keys:

        - ``voltage``, ``current`` – first sweep (convenience aliases).
        - ``dt`` – sampling interval in seconds.
        - ``sampling_rate`` – in Hz.
        - ``n_sweeps`` – number of sweeps.
        - ``sweeps`` – list of dicts, each with ``voltage`` and ``current``.
        - ``epochs`` – list of dicts describing the ABF epoch table
          (keys: ``type``, ``p1``, ``p2``, ``level``).
        - ``stimulus_p1``, ``stimulus_p2`` – sample range used for cropping
          (present only when *stimulus_epoch* is not None).
    """
    try:
        import pyabf
    except ImportError:
        raise ImportError(
            "pyabf is required for ABF file loading. "
            "Install with: pip install dynagain[io]"
        )

    abf_kwargs = {}
    if stimulus_file_folder is not None:
        abf_kwargs["stimulusFileFolder"] = str(stimulus_file_folder)

    abf = pyabf.ABF(str(filepath), **abf_kwargs)
    dt = 1.0 / abf.dataRate  # seconds

    epochs = _read_epochs(abf)

    # Determine crop range
    if stimulus_epoch is not None:
        if stimulus_epoch < 0 or stimulus_epoch >= len(epochs):
            raise ValueError(
                f"stimulus_epoch={stimulus_epoch} out of range "
                f"(file has {len(epochs)} epochs)"
            )
        crop_p1 = epochs[stimulus_epoch]["p1"]
        crop_p2 = epochs[-1]["p2"]
    else:
        crop_p1 = None
        crop_p2 = None

    sweeps = []
    for sweep_idx in range(abf.sweepCount):
        sweep_data: dict = {}
        for ch in range(abf.channelCount):
            abf.setSweep(sweep_idx, channel=ch)
            units = abf.sweepUnitsY.strip()
            data = abf.sweepY.copy()

            if units in ("mV", "V"):
                if units == "mV":
                    data *= 1e-3
                sweep_data["voltage"] = data
            elif units in ("pA", "nA", "A"):
                if units == "pA":
                    data *= 1e-12
                elif units == "nA":
                    data *= 1e-9
                sweep_data["current"] = data

        # Crop to stimulus epoch if requested
        if crop_p1 is not None:
            for key in ("voltage", "current"):
                if key in sweep_data:
                    sweep_data[key] = sweep_data[key][crop_p1:crop_p2]

        sweeps.append(sweep_data)

    # Trim trailing holding period
    if trim_holding and crop_p1 is not None:
        # Try command waveform first (exact), fall back to variance detection
        trim_end: int | None = None

        # Approach 1: DAC command waveform (if stimulus file is available)
        try:
            abf.setSweep(0, channel=0)
            cmd = abf.sweepC
            if cmd is not None and not np.all(np.isnan(cmd)):
                # Find last sample where command differs from holding
                holding = cmd[0] if crop_p1 == 0 else cmd[crop_p1 - 1]
                active = np.where(np.abs(cmd[crop_p1:crop_p2] - holding) > 1e-6)[0]
                if active.size > 0:
                    trim_end = int(active[-1]) + 1  # length relative to crop_p1
        except Exception:
            pass

        # Approach 2: variance-based detection
        if trim_end is None:
            current_trace = sweeps[0].get("current")
            if current_trace is not None:
                _, last = detect_stimulus_region(current_trace, dt)
                trim_end = last + 1

        if trim_end is not None:
            for sw in sweeps:
                for key in ("voltage", "current"):
                    if key in sw:
                        sw[key] = sw[key][:trim_end]

    result: dict = {
        "dt": dt,
        "sampling_rate": abf.dataRate,
        "n_sweeps": abf.sweepCount,
        "sweeps": sweeps,
        "epochs": epochs,
    }

    if crop_p1 is not None:
        result["stimulus_p1"] = crop_p1
        result["stimulus_p2"] = crop_p2

    # For convenience, expose first sweep's data at top level
    if sweeps:
        result["voltage"] = sweeps[0].get("voltage")
        result["current"] = sweeps[0].get("current")

    return result


def detect_stimulus_region(
    current: np.ndarray,
    dt: float,
    window_s: float = 0.1,
    threshold_frac: float = 0.01,
) -> tuple[int, int]:
    """Detect the stimulus region in a current trace by variance.

    Many ABF protocols include a short holding period (flat baseline)
    before and/or after the actual stimulus injection.  This function
    finds the contiguous region where the local variance of *current*
    exceeds a fraction of its peak, effectively trimming the silent
    holding periods.

    Args:
        current: Current trace in amperes.
        dt: Sampling interval in seconds.
        window_s: Width of the sliding window in seconds (default 0.1 s).
        threshold_frac: Fraction of the peak rolling variance used as the
            activity threshold (default 0.01 = 1 %).

    Returns:
        ``(first, last)`` — sample indices of the first and last active
        samples (inclusive).  Crop with ``current[first : last + 1]``.
    """
    from scipy.ndimage import uniform_filter1d

    win = max(1, int(window_s / dt))
    i_sq = uniform_filter1d(current.astype(np.float64) ** 2, win)
    i_mean = uniform_filter1d(current.astype(np.float64), win)
    rolling_var = i_sq - i_mean ** 2

    peak_var = rolling_var[win:-win].max() if len(rolling_var) > 2 * win else rolling_var.max()
    active = rolling_var > peak_var * threshold_frac
    active_idx = np.where(active)[0]

    if active_idx.size == 0:
        return 0, len(current) - 1

    return int(active_idx[0]), int(active_idx[-1])


def load_traces_from_folder(
    folder: str | Path,
    extension: str = ".abf",
    recursive: bool = True,
) -> list[dict]:
    """Load all ABF or CFS files from a folder hierarchy.

    Args:
        folder: Root folder to search.
        extension: File extension to match. ``".cfs"`` loads files with
            :func:`load_cfs` (default channel detection), anything else
            with :func:`load_abf`.
        recursive: Whether to search subfolders.

    Returns:
        List of dicts, each the result of :func:`load_abf` or
        :func:`load_cfs` for one file.
    """
    folder = Path(folder)
    pattern = f"**/*{extension}" if recursive else f"*{extension}"
    files = sorted(folder.glob(pattern))
    loader = load_cfs if extension.lower() == ".cfs" else load_abf

    results = []
    for f in files:
        try:
            results.append(loader(f))
        except Exception as e:
            print(f"Warning: Could not load {f}: {e}")

    return results


# ---------------------------------------------------------------------------
# CFS files (CED Signal): format reading lives in dynagain.cfs
# ---------------------------------------------------------------------------

_SI_PREFIXES = {
    "": 1.0, "k": 1e3, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6,
    "n": 1e-9, "p": 1e-12, "f": 1e-15,
}


def _si_factor(unit: str, base: str) -> float | None:
    """Return the factor converting *unit* to the SI unit *base*, or None.

    ``_si_factor("mV", "V") == 1e-3``; ``_si_factor("pA", "V") is None``.
    """
    unit = unit.strip()
    if not unit.endswith(base):
        return None
    return _SI_PREFIXES.get(unit[: -len(base)])


#: A membrane potential stays within about ±0.2 V. A larger voltage after
#: scaling points to an amplifier output with gain (e.g. x10) stored in plain
#: "V" by an uncalibrated Signal setup, or to a mV/V mix-up.
_CFS_MAX_PLAUSIBLE_VOLTAGE = 0.3


def _resolve_cfs_channel(
    channels: list[dict], spec: int | str | None, base: str, skip: Container[int] = ()
) -> int | None:
    """Return the index of the channel given by *spec* (index or name), or,
    when *spec* is None, the first channel not in *skip* whose y units convert
    to *base*."""
    if isinstance(spec, int):
        if not 0 <= spec < len(channels):
            raise ValueError(f"channel index {spec} out of range (file has {len(channels)})")
        return spec
    if isinstance(spec, str):
        for i, ch in enumerate(channels):
            if ch["name"] == spec:
                return i
        names = [ch["name"] for ch in channels]
        raise ValueError(f"no channel named {spec!r}; channels are {names}")
    for i, ch in enumerate(channels):
        if i in skip or ch["kind"] == "matrix":
            continue
        if _si_factor(ch["y_units"], base) is not None:
            return i
    return None


def load_cfs(
    filepath: str | Path,
    voltage_channel: int | str | None = None,
    current_channel: int | str | None = None,
    voltage_scale: float | None = None,
    current_scale: float | None = None,
    stimulus_window: tuple[float, float] | None = None,
) -> dict:
    """Load a CFS file written by CED Signal and return voltage/current traces.

    Every data section (Signal "frame" / sweep) becomes one sweep. Channels
    are identified by their units unless given explicitly: the first channel
    in volts (V, mV, µV, ...) is the voltage, the first in amperes
    (A, nA, pA, ...) is the current. Channels given explicitly are not
    considered by this detection. Both are converted to SI units.

    If Signal was not calibrated for the amplifier, a channel may carry the
    raw ADC unit (often ``"V"`` for the current monitor too). Then pass
    *current_channel* and *current_scale* (amperes per stored unit, i.e.
    1 / the amplifier's current-monitor gain) explicitly.

    This is ``sweeps_from_cfs(read_cfs(filepath), ...)``. If the file has
    already been read with :func:`dynagain.cfs.read_cfs` (e.g. to inspect
    it), pass that result to :func:`sweeps_from_cfs` instead of reading the
    file again.

    Args:
        filepath: Path to the ``.cfs`` file.
        voltage_channel: Index or name of the voltage channel.
        current_channel: Index or name of the current channel.
        voltage_scale: Factor converting the stored voltage values to volts.
            Default: derived from the channel units.
        current_scale: Factor converting the stored current values to
            amperes. Default: derived from the channel units.
        stimulus_window: ``(t0, t1)`` in seconds: crop every sweep to
            ``t0 <= t < t1``, counted from the first sample of the sweep
            (the section's x offset is ignored). Use it to drop holding
            periods before and after the stimulus when the protocol timing
            is known. Default: keep the whole sweep.

    Returns:
        dict with the same core keys as :func:`load_abf`:

        - ``voltage``, ``current`` – first sweep (convenience aliases).
        - ``dt`` – sampling interval in seconds.
        - ``sampling_rate`` – in Hz.
        - ``n_sweeps`` – number of sweeps (data sections).
        - ``sweeps`` – list of dicts, each with ``voltage`` and ``current``.
        - ``stimulus_p1``, ``stimulus_p2`` – sample range kept (present
          only when *stimulus_window* is given).

        plus CFS metadata: ``channels`` (name and units of every channel),
        ``voltage_channel`` / ``current_channel`` (indices used),
        ``voltage_scale`` / ``current_scale`` (factors applied: SI value =
        stored value × scale), ``comment``, ``date``, ``time``,
        ``file_variables`` and ``section_variables`` (one list of variables
        per sweep).

    Raises:
        ValueError: If a channel cannot be identified, its units cannot be
            converted to SI, voltage and current are sampled differently, or
            *stimulus_window* does not fit into every sweep.

    Warns:
        UserWarning: If the voltage exceeds ±0.3 V after scaling, which no
            membrane potential does (e.g. an uncalibrated x10 amplifier
            output stored in "V": pass ``voltage_scale=0.1``).
    """
    return _sweeps_from_cfs(
        read_cfs(filepath), voltage_channel, current_channel,
        voltage_scale, current_scale, stimulus_window, stacklevel=3,
    )


def sweeps_from_cfs(
    cfs: dict,
    voltage_channel: int | str | None = None,
    current_channel: int | str | None = None,
    voltage_scale: float | None = None,
    current_scale: float | None = None,
    stimulus_window: tuple[float, float] | None = None,
) -> dict:
    """Pick voltage and current from an already-read CFS file, in SI units.

    Does the work of :func:`load_cfs` on the result of
    :func:`dynagain.cfs.read_cfs`, so that a file read for inspection is not
    read and decoded a second time::

        cfs = read_cfs("recording.cfs")   # look at channels, units, variables
        data = sweeps_from_cfs(cfs, current_channel="Imon", current_scale=1e-8)

    Arguments, return value, errors and warnings are those of
    :func:`load_cfs`.
    """
    return _sweeps_from_cfs(
        cfs, voltage_channel, current_channel,
        voltage_scale, current_scale, stimulus_window, stacklevel=3,
    )


def _sweeps_from_cfs(
    cfs: dict,
    voltage_channel: int | str | None,
    current_channel: int | str | None,
    voltage_scale: float | None,
    current_scale: float | None,
    stimulus_window: tuple[float, float] | None,
    stacklevel: int,
) -> dict:
    """Implementation of :func:`sweeps_from_cfs`; *stacklevel* points the
    voltage warning at the caller of the public function."""
    channels = cfs["channels"]
    listing = ", ".join(f"{i}: {c['name']!r} [{c['y_units']}]" for i, c in enumerate(channels))

    # Explicitly given channels first, so that unit detection skips them: an
    # uncalibrated current monitor stored in "V" must not also become the voltage.
    v_idx = i_idx = None
    if voltage_channel is not None:
        v_idx = _resolve_cfs_channel(channels, voltage_channel, "V")
    if current_channel is not None:
        i_idx = _resolve_cfs_channel(channels, current_channel, "A")
    if v_idx is None:
        v_idx = _resolve_cfs_channel(channels, None, "V", skip={i_idx})
    if i_idx is None:
        i_idx = _resolve_cfs_channel(channels, None, "A", skip={v_idx})
    if v_idx is None or i_idx is None:
        missing = "voltage" if v_idx is None else "current"
        raise ValueError(
            f"Could not identify the {missing} channel from the units ({listing}). "
            f"Pass {missing}_channel (and {missing}_scale if the units are not SI)."
        )
    if v_idx == i_idx:
        raise ValueError(f"voltage and current channel are the same ({v_idx}): {listing}")

    def scale_for(idx: int, given: float | None, base: str, what: str) -> float:
        if given is not None:
            return float(given)
        factor = _si_factor(channels[idx]["y_units"], base)
        if factor is None:
            raise ValueError(
                f"Units {channels[idx]['y_units']!r} of {what} channel {idx} cannot be "
                f"converted to {base}; pass {what}_scale."
            )
        return factor

    v_scale = scale_for(v_idx, voltage_scale, "V", "voltage")
    i_scale = scale_for(i_idx, current_scale, "A", "current")

    def dt_of(sec: dict, idx: int) -> float:
        x_units = channels[idx]["x_units"] or "s"
        factor = _si_factor(x_units, "s")
        if factor is None:
            raise ValueError(f"x units {x_units!r} of channel {idx} are not a time unit")
        return sec["channels"][idx]["x_increment"] * factor

    sweeps = []
    dt = None
    for n, sec in enumerate(cfs["sections"]):
        v_dt, i_dt = dt_of(sec, v_idx), dt_of(sec, i_idx)
        if not np.isclose(v_dt, i_dt, rtol=1e-6, atol=0):
            raise ValueError(
                f"Section {n}: voltage (dt={v_dt:g} s) and current (dt={i_dt:g} s) "
                "are sampled at different rates"
            )
        if dt is None:
            dt = v_dt
        elif not np.isclose(dt, v_dt, rtol=1e-6, atol=0):
            raise ValueError(f"Section {n}: sampling interval {v_dt:g} s differs from {dt:g} s")
        for idx in (v_idx, i_idx):
            if sec["channels"][idx]["data"] is None:
                raise ValueError(f"Section {n}: channel {idx} contains no readable waveform data")
        sweeps.append(
            {
                "voltage": sec["channels"][v_idx]["data"] * v_scale,
                "current": sec["channels"][i_idx]["data"] * i_scale,
            }
        )

    if dt is None or dt <= 0:
        raise ValueError("CFS data has no data sections or an invalid sampling interval")

    crop: dict = {}
    if stimulus_window is not None:
        t0, t1 = stimulus_window
        p1, p2 = int(round(t0 / dt)), int(round(t1 / dt))
        shortest = min(len(sw["voltage"]) for sw in sweeps)
        if not 0 <= p1 < p2 <= shortest:
            raise ValueError(
                f"stimulus_window={stimulus_window!r} must satisfy 0 <= t0 < t1 <= "
                f"{shortest * dt:g} s (length of the shortest sweep)"
            )
        for sw in sweeps:
            sw["voltage"] = sw["voltage"][p1:p2]
            sw["current"] = sw["current"][p1:p2]
        crop = {"stimulus_p1": p1, "stimulus_p2": p2}

    v_max = max(float(np.max(np.abs(sw["voltage"]))) for sw in sweeps)
    if v_max > _CFS_MAX_PLAUSIBLE_VOLTAGE:
        ch = channels[v_idx]
        warnings.warn(
            f"Voltage channel {v_idx} {ch['name']!r} [{ch['y_units']}] reaches {v_max:.3g} V "
            f"after scaling by {v_scale:g}, but a membrane potential stays within about "
            "±0.2 V. If this is an amplifier output with gain (e.g. x10), pass "
            "voltage_scale=1/gain.",
            stacklevel=stacklevel,
        )

    result: dict = {
        "dt": dt,
        "sampling_rate": 1.0 / dt,
        "n_sweeps": len(sweeps),
        "sweeps": sweeps,
        **crop,
        "channels": [{"name": c["name"], "y_units": c["y_units"]} for c in channels],
        "voltage_channel": v_idx,
        "current_channel": i_idx,
        "voltage_scale": v_scale,
        "current_scale": i_scale,
        "comment": cfs["comment"],
        "date": cfs["date"],
        "time": cfs["time"],
        "file_variables": cfs["file_variables"],
        "section_variables": [sec["variables"] for sec in cfs["sections"]],
        "voltage": sweeps[0]["voltage"],
        "current": sweeps[0]["current"],
    }
    return result
