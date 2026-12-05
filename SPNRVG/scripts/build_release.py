"""Create a source-only GitHub upload ZIP, excluding local data and old experiments."""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "pyproject.toml",
    ".gitignore",
    ".gitattributes",
    "external-lock.json",
]
DIRECTORIES = ["src", "tests", "scripts", "configs", "requirements", "docs", ".github"]


def main():
    files = [ROOT / n for n in FILES]
    for directory in DIRECTORIES + ["data/manifests", "data/clips", "data/prompts"]:
        files.extend(
            p
            for p in (ROOT / directory).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and not any(part.endswith(".egg-info") for part in p.parts)
            and ".generated" not in p.parts
            and p.name != "local.yaml"
            and p.suffix != ".pyc"
        )
    files.append(ROOT / "data/README.md")
    files = sorted(set(files))
    output = ROOT / "dist"
    output.mkdir(exist_ok=True)
    archive = output / "SPNRVG-v0.1.0-source.zip"
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, "SPNRVG/" + p.relative_to(ROOT).as_posix())
        z.writestr("SPNRVG/RELEASE-SHA256.json", json.dumps(hashes, indent=2) + "\n")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert not any(n.endswith((".pt", ".pth", ".ckpt", ".mp4", ".avi")) for n in z.namelist())
        assert not any("/main/" in n or "/.local/" in n for n in z.namelist())
        assert not any(".egg-info/" in n for n in z.namelist())
    print(
        json.dumps(
            {
                "archive": str(archive),
                "files": len(files),
                "bytes": archive.stat().st_size,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
