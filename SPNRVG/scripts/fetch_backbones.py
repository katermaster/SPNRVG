"""Install pinned external source snapshots from local ZIPs or official GitHub."""

import argparse
import hashlib
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from spnrvg.io import safe_path, sha256

ROOT = Path(__file__).resolve().parents[1]


def install(archive, destination, expected):
    with zipfile.ZipFile(archive) as z:
        members = {n.split("/", 1)[1]: n for n in z.namelist() if "/" in n and not n.endswith("/")}
        if set(members) != set(expected):
            raise ValueError("Archive files do not match the pinned source snapshot")
        for name, member in members.items():
            safe_path(destination, name)
            if hashlib.sha256(z.read(member)).hexdigest() != expected[name]:
                raise ValueError(f"Pinned source mismatch: {name}")
        if destination.exists() and any(destination.iterdir()):
            if all(
                safe_path(destination, n).is_file() and sha256(safe_path(destination, n)) == h
                for n, h in expected.items()
            ):
                print(f"Already installed and verified: {destination}")
                return
            raise FileExistsError(f"Preserving modified external source: {destination}")
        for name, member in members.items():
            target = safe_path(destination, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(member))
    print(f"Installed {len(expected)} hash-verified files: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videocrafter-zip")
    parser.add_argument("--vbench-zip")
    parser.add_argument("--download", action="store_true", help="Fetch absent ZIPs from official GitHub")
    a = parser.parse_args()
    locks = json.loads((ROOT / "external-lock.json").read_text())
    hashes = json.loads((ROOT / "docs/third-party-file-hashes.json").read_text())
    for key, folder in (("videocrafter", "VideoCrafter"), ("vbench", "VBench")):
        supplied = getattr(a, key + "_zip")
        if supplied:
            install(Path(supplied), ROOT / "external" / folder, hashes[key])
        elif a.download:
            url = locks[key]["repository"] + "/archive/" + locks[key]["revision"] + ".zip"
            with tempfile.TemporaryDirectory(dir=ROOT / ".local") as temporary:
                archive = Path(temporary) / "source.zip"
                urllib.request.urlretrieve(url, archive)
                install(archive, ROOT / "external" / folder, hashes[key])
        else:
            print(f"Skipped {key}: provide its ZIP or --download")


if __name__ == "__main__":
    (ROOT / ".local").mkdir(exist_ok=True)
    main()
