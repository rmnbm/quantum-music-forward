"""Regenerate the audio files: hear what each noise does to the music.

Run from the repository root:

    python scripts/make_audio.py                 # default settings
    python scripts/make_audio.py --strength 0.3  # stronger noise

Writes to audio/ (16-bit WAV, 44.1 kHz):

- {circuit}_ideal.wav            : melody played by the ideal machine
- {circuit}_{noise}.wav          : same circuit, same seed, on a noisy machine
- bell_{noise}_sweep_melody.wav  : Bell melody as the noise grows (p = 0, 0.1, ... 0.4),
                                   one short melody per strength, separated by silence
- bell_{noise}_sweep_chord.wav   : the exact Bell distribution as a chord, for the same
                                   strengths: Do + Fa when ideal, Ré and Mi fade in with noise

What to listen for (Bell circuit, mapping 00 Do, 01 Ré, 10 Mi, 11 Fa):
- ideal: only Do and Fa, the two qubits always agree;
- depolarizing and readout: Ré and Mi appear, the qubits disagree;
- amplitude damping: Do takes over, a 1 falls back to 0;
- phase damping: no audible change, it destroys coherence but not the Z counts.

Melodies use the same random seed as the Streamlit app for the same settings.
"""

import argparse
from pathlib import Path

from quantum_music.audio import join_segments, probs_to_chord, samples_to_audio, save_wav
from quantum_music.circuits import NOTES, build_bell, build_hadamard
from quantum_music.noise import (
    NOISE_KINDS,
    exact_noisy_probabilities,
    make_noise_model,
    run_noisy_samples,
)

OUT = Path(__file__).resolve().parents[1] / "audio"
CIRCUITS = {"hadamard": build_hadamard, "bell": build_bell}
SWEEP = [0.0, 0.1, 0.2, 0.3, 0.4]


def noisy_samples(circuit, kind, p, notes, seed):
    """Shot-by-shot outcomes on a machine with noise `kind` of strength p (none if p = 0)."""
    model = make_noise_model(**{kind: p}) if kind and p > 0 else None
    return run_noisy_samples(circuit, model, shots=notes, seed=seed)


def describe(samples):
    """'Do Fa Do ...' for the console."""
    return " ".join(NOTES[len(s)][s] for s in samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--strength", type=float, default=0.2, help="noise strength p")
    parser.add_argument("--notes", type=int, default=16, help="notes per melody")
    parser.add_argument("--sweep-notes", type=int, default=8, help="notes per sweep step")
    parser.add_argument("--seed", type=int, default=42, help="simulator seed")
    parser.add_argument("--out", type=Path, default=OUT, help="output folder")
    args = parser.parse_args()

    # 1. Ideal vs noisy melody, for each circuit and each noise model
    for name, build in CIRCUITS.items():
        circuit = build()
        ideal = noisy_samples(circuit, None, 0, args.notes, args.seed)
        print(f"{name:<9} ideal{'':<14} {describe(ideal)}")
        save_wav(samples_to_audio(ideal), args.out / f"{name}_ideal.wav")
        for kind in NOISE_KINDS:
            samples = noisy_samples(circuit, kind, args.strength, args.notes, args.seed)
            print(f"{name:<9} {kind:<19} {describe(samples)}")
            save_wav(samples_to_audio(samples), args.out / f"{name}_{kind}.wav")

    # 2. Bell circuit: the noise grows, as a melody and as a chord
    bell = build_bell()
    for kind in NOISE_KINDS:
        melodies = [
            samples_to_audio(noisy_samples(bell, kind, p, args.sweep_notes, args.seed))
            for p in SWEEP
        ]
        chords = [probs_to_chord(exact_noisy_probabilities(bell, **{kind: p})) for p in SWEEP]
        save_wav(join_segments(melodies, gap=0.6), args.out / f"bell_{kind}_sweep_melody.wav")
        save_wav(join_segments(chords, gap=0.4), args.out / f"bell_{kind}_sweep_chord.wav")

    print(f"-> {len(list(args.out.glob('*.wav')))} WAV files in {args.out}")


if __name__ == "__main__":
    main()
