"""Quantum Music - interactive demo (Team 1, forward problem).

Pick a circuit, a noise model and its strength, then compare the measured
distribution with theory and listen to the melody played by the measurements.

Run from the repository root:

    streamlit run app/streamlit_app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

from quantum_music.audio import SAMPLE_RATE, samples_to_audio
from quantum_music.circuits import NOTES, build_bell, build_hadamard, exact_probabilities
from quantum_music.noise import (
    NOISE_KINDS,
    exact_noisy_probabilities,
    make_noise_model,
    run_noisy_counts,
    run_noisy_samples,
)
from quantum_music.theory import tvd

CIRCUITS = {"Hadamard (1 qubit)": build_hadamard, "Bell (2 qubits)": build_bell}
NOISE_OPTIONS = {
    "none": "No noise",
    "depolarizing": "Depolarizing",
    "amplitude_damping": "Amplitude damping (T1)",
    "phase_damping": "Phase damping (T2)",
    "readout": "Readout bit-flip",
}
assert set(NOISE_OPTIONS) == {"none", *NOISE_KINDS}
NOISE_HELP = {
    "none": "Ideal machine: only the randomness of quantum measurement remains.",
    "depolarizing": "Replaces the state with randomness after each gate: "
    "flattens the distribution.",
    "amplitude_damping": "T1 relaxation: a 1 tends to fall back to 0.",
    "phase_damping": "T2 dephasing: destroys coherence. Invisible in Z counts, visible in X/Y.",
    "readout": "The state is perfect, but the measurement reads the wrong bit.",
}


@st.cache_data(max_entries=64)
def simulate(circuit_name, noise_kind, strength, shots, melody_len, seed):
    """Run the ideal and noisy circuits; return counts, exact probabilities and melodies."""
    circuit = CIRCUITS[circuit_name]()
    strengths = {} if noise_kind == "none" or strength == 0 else {noise_kind: strength}
    model = make_noise_model(**strengths) if strengths else None
    return {
        "theory": exact_probabilities(circuit),
        "theory_noisy": exact_noisy_probabilities(circuit, **strengths),
        "counts_ideal": run_noisy_counts(circuit, None, shots=shots, seed=seed),
        "counts_noisy": run_noisy_counts(circuit, model, shots=shots, seed=seed),
        "melody_ideal": run_noisy_samples(circuit, None, shots=melody_len, seed=seed),
        "melody_noisy": run_noisy_samples(circuit, model, shots=melody_len, seed=seed),
        "diagram": circuit.draw("text").single_string(),
    }


st.set_page_config(page_title="Quantum Music", page_icon=":material/music_note:", layout="wide")

st.title(":material/music_note: Quantum Music")
st.caption(
    "Team 1 · forward problem — why does the music change "
    "when the circuit or the noise changes?"
)

with st.container(border=True):
    left, right = st.columns(2)
    with left:
        circuit_name = st.segmented_control(
            "Circuit", list(CIRCUITS), default="Bell (2 qubits)", key="circuit"
        )
        noise_kind = st.segmented_control(
            "Noise model",
            list(NOISE_OPTIONS),
            format_func=NOISE_OPTIONS.get,
            default="readout",
            key="noise",
        )
    with right:
        strength = st.slider(
            "Noise strength p", 0.0, 0.5, 0.10, 0.01, key="strength",
            disabled=noise_kind in (None, "none"),
        )
        shots = st.select_slider(
            "Shots", options=[100, 250, 500, 1000, 2000, 5000], value=1000, key="shots"
        )
        c1, c2 = st.columns(2)
        melody_len = c1.number_input("Melody length (notes)", 4, 64, 16, key="melody_len")
        seed = c2.number_input("Random seed", 0, 10_000, 42, key="seed")

if circuit_name is None or noise_kind is None:
    st.info("Select a circuit and a noise model.")
    st.stop()

st.caption(NOISE_HELP[noise_kind])

res = simulate(circuit_name, noise_kind, strength, shots, int(melody_len), int(seed))
keys = list(res["theory"])
notes = NOTES[len(keys[0])]
freq_ideal = {k: res["counts_ideal"].get(k, 0) / shots for k in keys}
freq_noisy = {k: res["counts_noisy"].get(k, 0) / shots for k in keys}

# --- Key numbers ---------------------------------------------------------------
m1, m2, m3 = st.columns(3)
m1.metric(
    "Distance ideal → noisy (theory)",
    f"{tvd(res['theory'], res['theory_noisy']):.3f}",
    help="Total variation distance between the exact distributions. 0 = identical.",
    border=True,
)
m2.metric(
    "Distance measured ↔ noisy theory",
    f"{tvd(freq_noisy, res['theory_noisy']):.3f}",
    help="Only finite-shot fluctuations: shrinks like 1/√shots.",
    border=True,
)
if len(keys[0]) == 2:
    wrong = freq_noisy["01"] + freq_noisy["10"]
    m3.metric(
        "Anti-correlated outcomes (01 + 10)",
        f"{wrong:.1%}",
        help="0 % for a perfect Bell state: the two qubits always agree.",
        border=True,
    )
else:
    m3.metric(
        "P(1) measured", f"{freq_noisy['1']:.1%}", help="50 % for an ideal H gate.", border=True
    )

# --- Distribution chart --------------------------------------------------------
rows = []
for k in keys:
    label = f"{k} · {notes[k]}"
    rows += [
        {"outcome": label, "series": "Theory (ideal)", "probability": res["theory"][k]},
        {"outcome": label, "series": "Theory (with noise)", "probability": res["theory_noisy"][k]},
        {"outcome": label, "series": f"Measured, {shots} shots", "probability": freq_noisy[k]},
    ]
df = pd.DataFrame(rows)
chart = (
    alt.Chart(df)
    .mark_bar()
    .encode(
        x=alt.X("outcome:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="series:N",
        y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top")),
        tooltip=["outcome", "series", alt.Tooltip("probability:Q", format=".1%")],
    )
    .properties(height=340)
)

chart_col, circ_col = st.columns([3, 1])
with chart_col:
    st.subheader("Outcome distribution")
    st.altair_chart(chart, alt="Grouped bars: ideal theory, noisy theory and measured frequency")
with circ_col:
    st.subheader("Circuit")
    st.code(res["diagram"], language=None)
    st.caption("Noise is applied after each gate (state noise) or at measurement (readout).")

# --- Music -------------------------------------------------------------------------
st.subheader("Listen")
a, b = st.columns(2)
for col, title, melody in (
    (a, "Ideal machine", res["melody_ideal"]),
    (b, f"{NOISE_OPTIONS[noise_kind]}" + ("" if noise_kind == "none" else f" (p = {strength:.2f})"),
     res["melody_noisy"]),
):
    with col.container(border=True):
        st.markdown(f"**{title}**")
        st.audio(samples_to_audio(melody), sample_rate=SAMPLE_RATE)
        st.caption(" · ".join(notes[s] for s in melody))
