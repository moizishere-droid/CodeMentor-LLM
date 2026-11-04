"""The deployed API and UI must match the canonical source."""
import subprocess
import sys
from pathlib import Path

def test_combined_source_matches():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, str(root / "scripts/sync_space.py"), "--check"], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_linux_startup_script_uses_unix_line_endings():
    root = Path(__file__).resolve().parents[2]
    script = (root / "hf-combined/start.sh").read_bytes()
    assert script.startswith(b"#!/bin/bash\n")
    assert b"\r" not in script
