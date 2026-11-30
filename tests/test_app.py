"""Tests for the Streamlit demo app, run headless with Streamlit's AppTest. Run with: pytest"""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def run_app(**widgets):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    for key, value in widgets.items():
        at.session_state[key] = value
    if widgets:
        at.run()
    assert not at.exception, at.exception
    return at


def metric(at, label_start):
    return next(m.value for m in at.metric if m.label.startswith(label_start))


def test_default_bell_readout_matches_theory():
    at = run_app()
    # 10 % readout flips on a Bell state: P(01) + P(10) = 2 * 0.1 * 0.9 = 18 %
    assert metric(at, "Distance ideal") == "0.180"
    assert len(at.get("audio")) == 2


def test_no_noise_gives_zero_distance_and_only_do_fa():
    at = run_app(noise="none")
    assert metric(at, "Distance ideal") == "0.000"
    assert metric(at, "Anti-correlated") == "0.0%"
    for caption in at.caption[-2:]:
        assert set(caption.value.split(" · ")) <= {"Do", "Fa"}


def test_phase_damping_is_invisible_in_z_basis():
    at = run_app(noise="phase_damping", strength=0.3)
    assert metric(at, "Distance ideal") == "0.000"


def test_hadamard_circuit_shows_p1():
    at = run_app(circuit="Hadamard (1 qubit)", noise="none")
    assert metric(at, "P(1) measured").endswith("%")
