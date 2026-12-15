"""Smoke test: the audio script runs and writes readable WAV files. Run with: pytest"""

import os
import subprocess
import sys
from pathlib import Path

from scipy.io import wavfile

from quantum_music.audio import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_audio.py"


def test_make_audio_writes_all_wav_files(tmp_path):
    args = ["--notes", "4", "--sweep-notes", "2", "--out", str(tmp_path)]
    # The script must find the package even without `pip install -e .`
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, str(SCRIPT), *args], check=True, capture_output=True, env=env)
    files = sorted(tmp_path.glob("*.wav"))
    # 2 circuits x (ideal + 4 noises) + 4 noises x (melody + chord sweep)
    assert len(files) == 18
    for f in files:
        sr, data = wavfile.read(f)
        assert sr == SAMPLE_RATE
        assert len(data) > 0
