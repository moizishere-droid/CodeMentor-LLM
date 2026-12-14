"""Synchronize only public app source into the Hugging Face deployment package."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

def expected_files():
    result = {"streamlit_app.py": ROOT / "frontend/app.py", "requirements.txt": ROOT / "requirements.txt"}
    result.update({"api/" + p.name: p for p in (ROOT / "backend/api").glob("*.py")})
    result.update({"ui/" + p.relative_to(ROOT / "frontend/ui").as_posix(): p
                   for p in (ROOT / "frontend/ui").rglob("*") if p.is_file()
                   and "__pycache__" not in p.parts and p.suffix in {".py", ".css", ".html", ".jpg", ".png"}})
    return result

def sync(check=False):
    target = ROOT / "hf-combined"
    mismatches = []
    for relative, source in expected_files().items():
        destination = target / relative
        data = source.read_bytes()
        if not destination.exists() or destination.read_bytes() != data:
            mismatches.append(relative)
            if not check:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
    expected_api = {p.name for p in (ROOT / "backend/api").glob("*.py")}
    for stale in (target / "api").glob("*.py"):
        if stale.name not in expected_api:
            mismatches.append(stale.relative_to(target).as_posix())
            if not check:
                stale.unlink()
    if mismatches and check:
        print("Deployment source differs: " + ", ".join(mismatches))
        return 1
    print("Deployment source matches" if check else "Deployment source synchronized")
    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    sys.exit(sync(parser.parse_args().check))
