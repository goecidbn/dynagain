"""Tests for the CFS (CED Signal) reader: dynagain.cfs and dynagain.io.load_cfs."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from cfs_writer import write_cfs

import dynagain.io
from dynagain.cfs import read_cfs
from dynagain.io import load_cfs, load_traces_from_folder, sweeps_from_cfs

DEMO_FILE = Path(__file__).parent / "data" / "ced_demo.cfs"
DT = 5e-5  # 20 kHz, typical for Signal recordings


def _vi_sweeps(n_points, n_sweeps=1, seed=0):
    """Random voltage [mV] / current [pA] sweeps as (n_points, 2) arrays."""
    rng = np.random.default_rng(seed)
    return [
        np.column_stack(
            [-65 + 10 * rng.standard_normal(n_points), 100 + 50 * rng.standard_normal(n_points)]
        )
        for _ in range(n_sweeps)
    ]


# ---------------------------------------------------------------------------
# Reference file written by CED software
# ---------------------------------------------------------------------------


class TestCEDDemoFile:
    def test_header(self):
        cfs = read_cfs(DEMO_FILE)
        assert cfs["comment"] == "Demonstration of C version"
        assert cfs["date"] == "10/08/24"
        assert cfs["time"] == "12:03:14"
        assert [c["name"] for c in cfs["channels"]] == ["ECG", "Blood Pressure"]
        assert [c["y_units"] for c in cfs["channels"]] == ["mV", "Pa"]
        assert all(c["x_units"] == "s" for c in cfs["channels"])
        assert cfs["file_variables"] == [
            {"description": "CED example Program", "units": "SIMPLEW", "value": 210}
        ]

    def test_data(self):
        # Expected values as published in pythonCFS' test suite for this file.
        cfs = read_cfs(DEMO_FILE)
        assert len(cfs["sections"]) == 3
        for sec in cfs["sections"]:
            ecg, bp = (ch["data"] for ch in sec["channels"])
            assert ecg.shape == bp.shape == (256,)
            np.testing.assert_allclose(ecg[[0, 1, -1]], [0.0, 27.0336, -27.0336], rtol=1e-6)
            np.testing.assert_allclose(bp[[0, 1, -1]], [0.0, 13.5168, -13.5168], rtol=1e-6)

    def test_load_cfs_needs_explicit_current(self):
        # "Pa" is no current unit -> must be told which channel and scale to use.
        with pytest.raises(ValueError, match="current channel"):
            load_cfs(DEMO_FILE)
        # The ECG reaches 0.87 V: rightly flagged as no plausible membrane potential.
        with pytest.warns(UserWarning, match="membrane potential"):
            data = load_cfs(DEMO_FILE, current_channel="Blood Pressure", current_scale=1e-12)
        assert data["voltage_channel"] == 0 and data["current_channel"] == 1
        np.testing.assert_allclose(data["voltage"][1], 27.0336e-3, rtol=1e-6)
        np.testing.assert_allclose(data["current"][1], 13.5168e-12, rtol=1e-6)


# ---------------------------------------------------------------------------
# Synthetic Signal-like files
# ---------------------------------------------------------------------------


class TestReadCFS:
    @pytest.mark.parametrize("interleaved", [True, False])
    def test_values_exact(self, tmp_path, interleaved):
        path = tmp_path / "rec.cfs"
        stored = write_cfs(path, _vi_sweeps(5000, 3), DT, ["Vm", "Im"], ["mV", "pA"],
                           interleaved=interleaved)
        cfs = read_cfs(path)
        assert len(cfs["sections"]) == 3
        for sec, exp in zip(cfs["sections"], stored):
            for c in range(2):
                np.testing.assert_array_equal(sec["channels"][c]["data"], exp[:, c])

    def test_offset_applied_after_scale(self, tmp_path):
        # CED convention: value = raw * scale + offset
        path = tmp_path / "offset.cfs"
        stored = write_cfs(path, _vi_sweeps(2000), DT, ["Vm", "Im"], ["mV", "pA"],
                           y_offsets=[-60.0, 20.0])
        sec = read_cfs(path)["sections"][0]
        assert sec["channels"][0]["y_offset"] == -60.0
        np.testing.assert_array_equal(sec["channels"][0]["data"], stored[0][:, 0])
        np.testing.assert_array_equal(sec["channels"][1]["data"], stored[0][:, 1])

    def test_long_sweep(self, tmp_path):
        # > 65535 points per section (pythonCFS fails here); 20 s at 20 kHz.
        path = tmp_path / "long.cfs"
        stored = write_cfs(path, _vi_sweeps(400_000), DT, ["Vm", "Im"], ["mV", "pA"])
        data = read_cfs(path)["sections"][0]["channels"][0]["data"]
        assert data.shape == (400_000,)
        np.testing.assert_array_equal(data, stored[0][:, 0])

    def test_sweeps_of_different_length(self, tmp_path):
        path = tmp_path / "var.cfs"
        sweeps = _vi_sweeps(1000) + _vi_sweeps(3000, seed=1)
        write_cfs(path, sweeps, DT, ["Vm", "Im"], ["mV", "pA"])
        lengths = [s["channels"][0]["n_points"] for s in read_cfs(path)["sections"]]
        assert lengths == [1000, 3000]

    def test_non_ascii_path(self, tmp_path):
        path = tmp_path / "Zelle_Müller_µ.cfs"
        write_cfs(path, _vi_sweeps(100), DT, ["Vm", "Im"], ["mV", "pA"])
        assert read_cfs(str(path))["sections"][0]["channels"][0]["n_points"] == 100

    def test_not_a_cfs_file(self, tmp_path):
        path = tmp_path / "fake.cfs"
        path.write_bytes(b"ABF2" + b"\x00" * 500)
        with pytest.raises(ValueError, match="not a CFS"):
            read_cfs(path)

    def test_truncated_file(self, tmp_path):
        path = tmp_path / "rec.cfs"
        write_cfs(path, _vi_sweeps(1000), DT, ["Vm", "Im"], ["mV", "pA"])
        raw = path.read_bytes()
        path.write_bytes(raw[:-10])
        with pytest.raises(ValueError, match="truncated"):
            read_cfs(path)


class TestLoadCFS:
    def test_read_cfs_reexported(self):
        assert dynagain.io.read_cfs is read_cfs

    def test_si_units_and_dt(self, tmp_path):
        path = tmp_path / "rec.cfs"
        stored = write_cfs(path, _vi_sweeps(2000, 2), DT, ["Vm", "Im"], ["mV", "pA"])
        data = load_cfs(path)
        assert data["dt"] == DT
        assert data["sampling_rate"] == pytest.approx(20_000.0)
        assert data["n_sweeps"] == 2
        assert (data["voltage_channel"], data["current_channel"]) == (0, 1)
        for sw, exp in zip(data["sweeps"], stored):
            np.testing.assert_allclose(sw["voltage"], exp[:, 0] * 1e-3, rtol=1e-12)
            np.testing.assert_allclose(sw["current"], exp[:, 1] * 1e-12, rtol=1e-12)
        np.testing.assert_array_equal(data["voltage"], data["sweeps"][0]["voltage"])
        assert data["channels"] == [{"name": "Vm", "y_units": "mV"},
                                    {"name": "Im", "y_units": "pA"}]
        assert (data["voltage_scale"], data["current_scale"]) == (1e-3, 1e-12)
        assert "stimulus_p1" not in data

    @pytest.mark.parametrize(
        "units, factors", [(["V", "nA"], [1.0, 1e-9]), (["µV", "A"], [1e-6, 1.0])]
    )
    def test_unit_prefixes(self, tmp_path, units, factors):
        path = tmp_path / "rec.cfs"
        # Membrane potentials of about -65 mV, written in the channel's unit
        sweeps = [sw * [1e-3 / factors[0], 1.0] for sw in _vi_sweeps(500)]
        stored = write_cfs(path, sweeps, DT, ["Vm", "Im"], units)
        data = load_cfs(path)
        np.testing.assert_allclose(data["voltage"], stored[0][:, 0] * factors[0], rtol=1e-12)
        np.testing.assert_allclose(data["current"], stored[0][:, 1] * factors[1], rtol=1e-12)
        assert (data["voltage_scale"], data["current_scale"]) == tuple(factors)

    def test_channels_detected_by_units_not_order(self, tmp_path):
        path = tmp_path / "rec.cfs"
        sweeps = [sw[:, ::-1] for sw in _vi_sweeps(500)]  # current first
        write_cfs(path, sweeps, DT, ["Im", "Vm"], ["pA", "mV"])
        data = load_cfs(path)
        assert (data["voltage_channel"], data["current_channel"]) == (1, 0)

    def test_uncalibrated_current_channel(self, tmp_path):
        # Signal not calibrated for the amplifier: current monitor stored in V.
        path = tmp_path / "rec.cfs"
        stored = write_cfs(path, _vi_sweeps(500), DT, ["Vm", "Imon"], ["mV", "V"])
        with pytest.raises(ValueError, match="current channel"):
            load_cfs(path)
        gain = 2e-9  # A per V at the current-monitor output
        data = load_cfs(path, current_channel="Imon", current_scale=gain)
        np.testing.assert_allclose(data["current"], stored[0][:, 1] * gain, rtol=1e-12)
        assert (data["voltage_scale"], data["current_scale"]) == (1e-3, gain)

    @pytest.mark.parametrize("spec", ["Imon", 0])
    def test_named_current_channel_skipped_by_voltage_detection(self, tmp_path, spec):
        # Uncalibrated current monitor in "V" stored before the voltage channel:
        # naming only the current must not make channel 0 the voltage as well.
        path = tmp_path / "rec.cfs"
        sweeps = [sw[:, ::-1] for sw in _vi_sweeps(500)]
        write_cfs(path, sweeps, DT, ["Imon", "Vm"], ["V", "mV"])
        data = load_cfs(path, current_channel=spec, current_scale=1e-8)
        assert (data["voltage_channel"], data["current_channel"]) == (1, 0)

    def test_implausible_voltage_warns(self, tmp_path):
        # Uncalibrated x10 membrane-potential output stored in plain "V"
        path = tmp_path / "rec.cfs"
        sweeps = [sw * [10e-3, 1.0] for sw in _vi_sweeps(500)]  # -0.65 V
        write_cfs(path, sweeps, DT, ["10Vm", "Im"], ["V", "pA"])
        with pytest.warns(UserWarning, match="voltage_scale=1/gain"):
            data = load_cfs(path)
        assert np.median(data["voltage"]) == pytest.approx(-0.65, abs=0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data = load_cfs(path, voltage_scale=0.1)
        assert np.median(data["voltage"]) == pytest.approx(-0.065, abs=0.005)

    def test_stimulus_window(self, tmp_path):
        path = tmp_path / "rec.cfs"
        stored = write_cfs(path, _vi_sweeps(2000, 2), DT, ["Vm", "Im"], ["mV", "pA"])
        data = load_cfs(path, stimulus_window=(0.02, 0.07))  # samples 400-1399
        assert (data["stimulus_p1"], data["stimulus_p2"]) == (400, 1400)
        for sw, exp in zip(data["sweeps"], stored):
            np.testing.assert_allclose(sw["voltage"], exp[400:1400, 0] * 1e-3, rtol=1e-12)
            np.testing.assert_allclose(sw["current"], exp[400:1400, 1] * 1e-12, rtol=1e-12)
        np.testing.assert_array_equal(data["current"], data["sweeps"][0]["current"])

    @pytest.mark.parametrize("window", [(0.0, 0.2), (0.07, 0.02), (-0.01, 0.05)])
    def test_stimulus_window_must_fit(self, tmp_path, window):
        path = tmp_path / "rec.cfs"
        write_cfs(path, _vi_sweeps(2000), DT, ["Vm", "Im"], ["mV", "pA"])  # 0.1 s
        with pytest.raises(ValueError, match="stimulus_window"):
            load_cfs(path, stimulus_window=window)

    def test_sweeps_from_cfs_matches_load_cfs(self, tmp_path):
        path = tmp_path / "rec.cfs"
        write_cfs(path, _vi_sweeps(1000, 2), DT, ["Vm", "Imon"], ["mV", "V"])
        kwargs = {"current_channel": "Imon", "current_scale": 1e-8, "stimulus_window": (0, 0.03)}
        a = load_cfs(path, **kwargs)
        b = sweeps_from_cfs(read_cfs(path), **kwargs)
        assert a.keys() == b.keys()
        for sa, sb in zip(a["sweeps"], b["sweeps"]):
            np.testing.assert_array_equal(sa["voltage"], sb["voltage"])
            np.testing.assert_array_equal(sa["current"], sb["current"])

    def test_explicit_channel_index(self, tmp_path):
        path = tmp_path / "rec.cfs"
        write_cfs(path, _vi_sweeps(500), DT, ["A", "B"], ["mV", "V"])
        data = load_cfs(path, voltage_channel=0, current_channel=1, current_scale=1e-9)
        assert (data["voltage_channel"], data["current_channel"]) == (0, 1)

    def test_bad_channel_spec(self, tmp_path):
        path = tmp_path / "rec.cfs"
        write_cfs(path, _vi_sweeps(100), DT, ["Vm", "Im"], ["mV", "pA"])
        with pytest.raises(ValueError, match="no channel named"):
            load_cfs(path, voltage_channel="Vmem")
        with pytest.raises(ValueError, match="out of range"):
            load_cfs(path, current_channel=5)
        with pytest.raises(ValueError, match="same"):
            load_cfs(path, voltage_channel=0, current_channel=0)

    def test_millisecond_x_units(self, tmp_path):
        path = tmp_path / "rec.cfs"
        write_cfs(path, _vi_sweeps(100), 0.05, ["Vm", "Im"], ["mV", "pA"], x_units="ms")
        assert load_cfs(path)["dt"] == pytest.approx(5e-5)

    def test_load_traces_from_folder(self, tmp_path):
        for i in range(2):
            write_cfs(tmp_path / f"cell{i}.cfs", _vi_sweeps(100, seed=i), DT,
                      ["Vm", "Im"], ["mV", "pA"])
        results = load_traces_from_folder(tmp_path, extension=".cfs")
        assert len(results) == 2
        assert all(r["dt"] == DT for r in results)


def test_pipeline_on_cfs_matches_arrays(tmp_path):
    """Loading through CFS changes the gain only by int16 quantisation."""
    from dynagain.pipeline import compute_dynamic_gain

    rng = np.random.default_rng(3)
    dt, n = 1e-4, 50_000
    current = 1e-10 * rng.standard_normal(n)
    voltage = np.full(n, -0.065)
    for idx in np.sort(rng.choice(np.arange(10, n - 10), 150, replace=False)):
        voltage[idx : idx + 3] = 0.02
    path = tmp_path / "cell.cfs"
    write_cfs(path, [np.column_stack([voltage * 1e3, current * 1e12])], dt,
              ["Vm", "Im"], ["mV", "pA"])
    data = load_cfs(path)

    kwargs = {"range_s": 0.05, "max_freq_points": 20}
    ref = compute_dynamic_gain([voltage], [current], dt, **kwargs)
    got = compute_dynamic_gain([data["voltage"]], [data["current"]], data["dt"], **kwargs)
    np.testing.assert_allclose(got.spikes.spike_times, ref.spikes.spike_times, atol=dt)
    np.testing.assert_array_equal(got.gain.freq_points, ref.gain.freq_points)
    np.testing.assert_allclose(got.gain.magnitude, ref.gain.magnitude, rtol=1e-3)
