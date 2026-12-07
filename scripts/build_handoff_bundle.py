"""Builds handoff_bundle.zip: every file this project needs that is gitignored (so a fresh
git clone/fork never gets it) but is required to run the app with real data, or useful to avoid
rebuilding from scratch. See HANDOFF.md for what each path is, its size, and where it came from.

Deliberately an explicit allowlist of paths (INCLUDE_PATHS below), not a walk of "everything
gitignored" -- a blind walk of that would also sweep up .env and any other local secret file.
An allowlist is the only guarantee strong enough to trust here. As a second layer of defense,
_check_no_secrets() refuses to build the archive if any small text/JSON file it includes
contains something that looks like an API key, and a final check confirms no ".env" entry ever
made it into the archive.

Output is intentionally *not* committed to git (see .gitignore) -- hand it to whoever is
receiving this project through whatever channel you already use for large file transfers, not
through git.

Run manually from the project root, with the project's .venv active:
    python scripts/build_handoff_bundle.py
"""

import hashlib
import sys
import zipfile
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ZIP = PROJECT_ROOT / "handoff_bundle.zip"
ZIP_CHECKSUM_FILE = PROJECT_ROOT / "handoff_bundle.zip.sha256"
MANIFEST_NAME = "handoff_checksums.sha256"

# See HANDOFF.md's "What's gitignored but required" table for what each of these is, its size,
# and where it came from.
INCLUDE_PATHS = [
    "data/processed/twin.db",
    "data/processed/chroma_db",
    "data/processed/simulated_gap_demo.json",
    "data/raw/wearable",
    "data/raw/genomics_snpeff_db",
]

# Never bundled even if present somewhere under an included directory -- these are git/OS
# housekeeping artifacts, not data this project needs.
EXCLUDE_NAMES = {".gitkeep", ".DS_Store"}

# Content guard for _check_no_secrets() -- a real Anthropic key or an env-style assignment
# showing up in one of the small text/JSON files this script bundles would mean something has
# gone wrong (none of INCLUDE_PATHS should ever contain either), so refuse rather than ship it.
FORBIDDEN_SUBSTRINGS = ["ANTHROPIC_API_KEY", "sk-ant-"]
TEXT_SCAN_SUFFIXES = {".json", ".txt", ""}
TEXT_SCAN_MAX_BYTES = 1_000_000


def _iter_files():
    for rel in INCLUDE_PATHS:
        path = PROJECT_ROOT / rel
        if not path.exists():
            raise FileNotFoundError(
                f"Expected {rel} to exist locally but it doesn't -- see HANDOFF.md's "
                "'What's gitignored but required' table for where it should come from."
            )
        if path.is_file():
            yield path, Path(rel)
        else:
            for file_path in sorted(path.rglob("*")):
                if file_path.is_file() and file_path.name not in EXCLUDE_NAMES:
                    yield file_path, file_path.relative_to(PROJECT_ROOT)


def _check_no_secrets(file_path: Path, arcname: Path) -> None:
    if arcname.name == ".env" or arcname.name.endswith(".env"):
        raise RuntimeError(f"Refusing to bundle {arcname} -- looks like an env file.")
    if file_path.suffix in TEXT_SCAN_SUFFIXES and file_path.stat().st_size < TEXT_SCAN_MAX_BYTES:
        text = file_path.read_text(errors="ignore")
        for marker in FORBIDDEN_SUBSTRINGS:
            if marker in text:
                raise RuntimeError(f"Refusing to bundle {arcname} -- contains {marker!r}.")


def main() -> None:
    files = list(_iter_files())
    if not files:
        raise RuntimeError("Nothing to bundle -- check INCLUDE_PATHS and HANDOFF.md.")

    checksum_lines = []
    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in files:
            _check_no_secrets(file_path, arcname)
            digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
            checksum_lines.append(f"{digest}  {arcname.as_posix()}")
            zf.write(file_path, arcname.as_posix())

        zf.writestr(MANIFEST_NAME, "\n".join(checksum_lines) + "\n")

    with zipfile.ZipFile(OUTPUT_ZIP) as zf:
        names = zf.namelist()
        assert not any(name == ".env" or name.endswith("/.env") for name in names), (
            "A .env entry made it into the archive -- this should be impossible given "
            "INCLUDE_PATHS; aborting rather than hand off a bundle that might contain one."
        )

    zip_digest = hashlib.sha256(OUTPUT_ZIP.read_bytes()).hexdigest()
    ZIP_CHECKSUM_FILE.write_text(f"{zip_digest}  {OUTPUT_ZIP.name}\n")

    size_mb = OUTPUT_ZIP.stat().st_size / 1_048_576
    print(f"Wrote {OUTPUT_ZIP} with {len(files)} files ({size_mb:.1f} MB).")
    print(f"Whole-archive checksum written to {ZIP_CHECKSUM_FILE.name}.")
    print(f"Per-file checksums written inside the zip as {MANIFEST_NAME}.")
    print()
    print("The recipient should verify with (from the repo root, after downloading both files):")
    print(f"    shasum -a 256 -c {ZIP_CHECKSUM_FILE.name}")
    print(f"    unzip {OUTPUT_ZIP.name} -d .")
    print(f"    shasum -a 256 -c {MANIFEST_NAME}")


if __name__ == "__main__":
    main()
