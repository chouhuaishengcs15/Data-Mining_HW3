"""Download X-Wines Slim v1.0 from Kaggle into data/source/ and verify it.

No Kaggle account is needed. Only the two CSV files are kept (label images are
not used). The checksums equal the ones published by the authors.
Source: https://www.kaggle.com/datasets/rogerioxavier/x-wines-slim-version

Usage: python3 data/download_xwines.py      (standard library only)
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "rogerioxavier/x-wines-slim-version")
OUT = Path(__file__).resolve().parent / "source"
SHA256 = {
    "XWines_Slim_1K_wines.csv":
        "b180f1691f69cdb6f567171b5d4d3666f6f63fb2eadfa667961c0523e6b6a9e5",
    "XWines_Slim_150K_ratings.csv":
        "65db041753727013139b9ad9cc545154a508f7d8585c778bb4e75c670859ca48",
}


def main():
    OUT.mkdir(exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
    print("downloading (about 44 MB, includes label images that are discarded)")
    with urllib.request.urlopen(req, timeout=300) as r:
        archive = zipfile.ZipFile(io.BytesIO(r.read()))
    members = {Path(n).name: n for n in archive.namelist()}
    for name, want in SHA256.items():
        data = archive.read(members[name])
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise SystemExit(f"checksum mismatch for {name}: {got}")
        (OUT / name).write_bytes(data)
        print(f"OK {name} ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
