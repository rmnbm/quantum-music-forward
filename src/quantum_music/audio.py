"""Audio synthesis: turn measurement outcomes into sound.

Each bitstring is mapped to a note name by ``quantum_music.circuits.NOTES``,
then to a frequency by ``NOTE_FREQS``, and rendered as a numpy array of
samples in [-1, 1] at ``SAMPLE_RATE``. Functions return arrays and never
play sound, so they can be used from scripts, tests and the app.
"""

from pathlib import Path

import numpy as np
from scipy.io import wavfile

from quantum_music.circuits import NOTES

SAMPLE_RATE = 44100


NOTE_FREQS = {"Do": 261.63, "Ré": 293.66, "Mi": 329.63, "Fa": 349.23}


def synth_note(freq, duration, sr=SAMPLE_RATE, amplitude=0.5):
    """Generate a pure sine tone.

    freq      : frequency in Hz (e.g. 261.63 for C4)
    duration  : length in seconds
    sr        : sample rate in samples per second
    amplitude : peak value, between 0 and 1
    Returns a 1-D numpy array of length int(sr * duration).
    """

    n = int(sr * duration)
    t = np.arange(n) / sr
    return apply_envelope(amplitude * np.sin(2 * np.pi * freq * t), sr=sr)


def apply_envelope(signal, sr=SAMPLE_RATE, attack=0.01, release=0.05):
    """Fade the signal in and out to avoid clicks.

    signal  : 1-D numpy array of samples
    sr      : sample rate in samples per second
    attack  : fade-in length in seconds
    release : fade-out length in seconds
    Returns a new array; the input is not modified.
    Ramps are shortened for notes shorter than attack + release.
    """

    n = len(signal)
    env = np.ones(n)
    a = min(int(sr * attack), int(n / 2))
    r = min(int(sr * release), int(n / 2))
    env[:a] *= np.linspace(0, 1, a)
    env[n - r :] *= np.linspace(1, 0, r)
    return signal * env


def samples_to_audio(samples, note_duration=0.25, sr=SAMPLE_RATE):
    """Turn a sequence of measurement outcomes into a melody.

    samples       : list of bitstrings in measurement order, as returned by
                    run_samples (e.g. ["11", "00", "00"])
    note_duration : length of each note in seconds
    sr            : sample rate in samples per second
    Each bitstring is mapped to a note name by NOTES, then to a frequency by
    NOTE_FREQS, and played for note_duration seconds; the notes are joined
    one after the other.
    Returns a 1-D numpy array of length len(samples) * int(sr * note_duration),
    or an empty array if samples is empty.
    """

    if len(samples) == 0:
        return np.zeros(0)

    notes = []
    for shot in samples:
        name = NOTES[len(shot)][shot]
        freq = NOTE_FREQS[name]
        notes.append(synth_note(freq, duration=note_duration, sr=sr))
    return np.concatenate(notes)


def silence(duration, sr=SAMPLE_RATE):
    """Return duration seconds of silence (an array of zeros)."""

    return np.zeros(int(sr * duration))


def join_segments(segments, gap=0.4, sr=SAMPLE_RATE):
    """Join signals one after the other, with gap seconds of silence between them.

    segments : list of 1-D numpy arrays (e.g. one melody per noise strength)
    gap      : silence between two segments, in seconds (none after the last one)
    Returns a 1-D numpy array, or an empty array if segments is empty.
    """

    if len(segments) == 0:
        return np.zeros(0)

    pause = silence(gap, sr=sr)
    parts = []
    for i, segment in enumerate(segments):
        if i > 0:
            parts.append(pause)
        parts.append(np.asarray(segment, dtype=float))
    return np.concatenate(parts)


def probs_to_chord(probs, duration=1.5, sr=SAMPLE_RATE, amplitude=0.5):
    """Play a whole distribution at once: one chord, each note as loud as its probability.

    probs     : {bitstring: probability}, e.g. exact_probabilities(build_bell())
    duration  : length of the chord in seconds
    amplitude : peak value of the chord, between 0 and 1
    Where samples_to_audio plays the random outcomes one by one, the chord plays the
    distribution itself, without shot noise: an ideal Bell state gives Do + Fa, and
    noise makes Ré and Mi fade in.
    Since the probabilities sum to 1, the peak stays below amplitude.
    Returns a 1-D numpy array of length int(sr * duration).
    """

    n = int(sr * duration)
    t = np.arange(n) / sr
    chord = np.zeros(n)
    for bits, p in probs.items():
        if p > 0:
            freq = NOTE_FREQS[NOTES[len(bits)][bits]]
            chord += p * np.sin(2 * np.pi * freq * t)
    return apply_envelope(amplitude * chord, sr=sr)


def save_wav(signal, path, sr=SAMPLE_RATE):
    """Write a signal to a 16-bit WAV file.

    signal : 1-D numpy array of samples in [-1, 1]; values outside are clipped
    path   : output file path (parent folders are created if needed)
    sr     : sample rate in samples per second
    Returns the path as a pathlib.Path.
    """

    clipped_signal = np.clip(signal, -1, 1)
    converted_signal = (clipped_signal * 32767).astype(np.int16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sr, converted_signal)
    return path
