"""Tests for the plotting functions. Run with: pytest"""

import matplotlib

matplotlib.use("Agg")  # no graphical window during tests

from quantum_music.circuits import THEORY
from quantum_music.plots import (
    plot_counts,
    plot_ideal_vs_noisy,
    plot_noise_sweep,
    save_fig,
)


def test_hadamard_histogram_has_two_bars_and_notes():
    ax = plot_counts({"0": 512, "1": 488}, THEORY["hadamard"])
    assert len(ax.patches) == 2
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["0\nDo", "1\nRé"]


def test_bell_histogram_accepts_missing_outcomes():
    # Without noise, the simulator does not return outcomes that never occur (01, 10).
    ax = plot_counts({"00": 503, "11": 497}, THEORY["bell"])
    assert len(ax.patches) == 4
    assert ax.patches[1].get_height() == 0


def test_save_fig_writes_png(tmp_path):
    ax = plot_counts({"0": 500, "1": 500}, THEORY["hadamard"])
    out = save_fig(ax.figure, tmp_path / "sub" / "h.png")
    assert out.exists() and out.stat().st_size > 0


def test_ideal_vs_noisy_has_two_bars_per_outcome():
    counts = {"00": 410, "01": 90, "10": 90, "11": 410}
    noisy = {"00": 0.41, "01": 0.09, "10": 0.09, "11": 0.41}
    ax = plot_ideal_vs_noisy(THEORY["bell"], counts, noisy)
    assert len(ax.patches) == 8
    # first four bars are the ideal theory, next four the measured frequencies
    assert [p.get_height() for p in ax.patches[:4]] == [0.5, 0.0, 0.0, 0.5]
    assert abs(ax.patches[5].get_height() - 0.09) < 1e-9


def test_ideal_vs_noisy_without_noisy_theory():
    ax = plot_ideal_vs_noisy(THEORY["hadamard"], {"0": 600, "1": 400})
    assert len(ax.patches) == 4
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0\nDo", "1\nRé"]


def test_noise_sweep_draws_one_line_per_curve_and_markers():
    x = [0.0, 0.25, 0.5]
    curves = {"a": [0, 0.1, 0.2], "b": [0, 0.05, 0.1]}
    ax = plot_noise_sweep(x, curves, measured={"a": ([0.0, 0.5], [0.01, 0.19])})
    # 2 exact curves + 1 marker series
    assert len(ax.lines) == 3
    assert ax.lines[1].get_color() == ax.lines[0].get_color()
