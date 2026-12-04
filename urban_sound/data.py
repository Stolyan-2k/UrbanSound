import csv
import hashlib
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

DATA_URL = "https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz"
DATA_MD5 = "9aa69802bbf37fb986f71ec1483a196e"
FOLDS = tuple(range(1, 11))


def dvc(*args):
    subprocess.run(["dvc", *map(str, args)], check=True, stdout=sys.stderr)


def pull(path, remote):
    if not path.exists() and path.with_suffix(".dvc").is_file():
        dvc("pull", "-r", remote, path.with_suffix(".dvc"))


def download_data(root, remote):
    try:
        pull(root, remote)
    except subprocess.CalledProcessError:
        if root.name != "UrbanSound8K":
            raise
        # A fresh clone can bootstrap its local DVC remote from Zenodo.
    metadata = root / "metadata" / "UrbanSound8K.csv"
    downloaded = not metadata.is_file()
    if downloaded:
        if root.exists():
            raise ValueError(f"Incomplete dataset directory: {root}")
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent) as folder:
            temporary = Path(folder)
            archive = temporary / "UrbanSound8K.tar.gz"
            urlretrieve(DATA_URL, archive)
            with archive.open("rb") as stream:
                digest = hashlib.file_digest(stream, "md5").hexdigest()
            if digest != DATA_MD5:
                raise ValueError("UrbanSound8K archive checksum mismatch")
            with tarfile.open(archive) as stream:
                stream.extractall(temporary, filter="data")
            shutil.move(temporary / "UrbanSound8K", root)
    pointer = root.with_suffix(".dvc")
    if downloaded or not pointer.is_file():
        dvc("add", root)
    dvc("push", "-r", remote, pointer)
    return metadata


def load_rows(root, folds, limit=None):
    metadata = root / "metadata" / "UrbanSound8K.csv"
    records = []
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for fold in folds:
        fold_rows = [row for row in rows if int(row["fold"]) == fold]
        if not fold_rows:
            raise ValueError(f"Missing UrbanSound8K fold {fold}")
        for row in fold_rows[:limit]:
            path = root / "audio" / f"fold{fold}" / row["slice_file_name"]
            records.append((path, int(row["classID"])))
    return records
