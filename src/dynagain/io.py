"""Data I/O for loading electrophysiology recordings.

Supports ABF files via pyabf (optional dependency).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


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
    """Load all ABF files from a folder hierarchy.

    Args:
        folder: Root folder to search.
        extension: File extension to match.
        recursive: Whether to search subfolders.

    Returns:
        List of dicts, each the result of load_abf for one file.
    """
    folder = Path(folder)
    pattern = f"**/*{extension}" if recursive else f"*{extension}"
    files = sorted(folder.glob(pattern))

    results = []
    for f in files:
        try:
            results.append(load_abf(f))
        except Exception as e:
            print(f"Warning: Could not load {f}: {e}")

    return results
