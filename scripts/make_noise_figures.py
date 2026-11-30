"""Regenerate the Checkpoint 3 noise figures (Bell circuit).

Run from the repository root:

    python scripts/make_noise_figures.py

Writes:
- figures/noise_ideal_vs_noisy.png : ideal vs noisy distribution, one panel per noise model
- figures/noise_sweep.png          : distance to the ideal distribution as the noise grows
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quantum_music.circuits import build_bell, exact_probabilities
from quantum_music.noise import (
    NOISE_KINDS,
    counts_to_probs,
    exact_noisy_probabilities,
    make_noise_model,
    run_noisy_counts,
)
from quantum_music.plots import plot_ideal_vs_noisy, plot_noise_sweep, save_fig
from quantum_music.theory import tvd

OUT = Path(__file__).resolve().parents[1] / "figures"
SHOTS = 4000
SEED = 2026
P_DEMO = 0.1

NAMES = {
    "depolarizing": "Depolarizing",
    "amplitude_damping": "Amplitude damping (T1)",
    "phase_damping": "Phase damping (T2)",
    "readout": "Readout bit-flip",
}

bell = build_bell()
ideal = exact_probabilities(bell)

# 1. Ideal vs noisy, one panel per noise model, same strength and shot count
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True)
for ax, kind in zip(axes.flat, NOISE_KINDS):
    counts = run_noisy_counts(bell, make_noise_model(**{kind: P_DEMO}), SHOTS, SEED)
    plot_ideal_vs_noisy(ideal, counts, exact_noisy_probabilities(bell, **{kind: P_DEMO}),
                        title=NAMES[kind], ax=ax)
    print(f"{kind:<18} {counts}")
fig.suptitle(f"Bell circuit: ideal vs noisy (p = {P_DEMO}, {SHOTS} shots)", fontweight="bold")
print("->", save_fig(fig, OUT / "noise_ideal_vs_noisy.png"))

# 2. Distance to the ideal distribution as the noise strength grows
fine = np.linspace(0, 0.5, 101)
coarse = np.linspace(0, 0.5, 11)
curves, measured = {}, {}
for kind in NOISE_KINDS:
    curves[NAMES[kind]] = [tvd(exact_noisy_probabilities(bell, **{kind: p}), ideal)
                           for p in fine]
    measured[NAMES[kind]] = (coarse, [
        tvd(counts_to_probs(run_noisy_counts(bell, make_noise_model(**{kind: p}),
                                             SHOTS, SEED + i)), ideal)
        for i, p in enumerate(coarse)
    ])
ax = plot_noise_sweep(
    fine, curves, measured,
    ylabel="distance to ideal (TVD)",
    title="Bell circuit: the stronger the noise, the further from the ideal music\n"
          "(lines: exact, markers: simulation)",
)
print("->", save_fig(ax.figure, OUT / "noise_sweep.png"))
