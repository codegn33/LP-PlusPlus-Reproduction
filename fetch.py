"""Prepare pinned upstream code, the three image archives, split files and RN50."""

from pathlib import Path
import hashlib, subprocess, tarfile, zipfile, os

ROOT = Path(__file__).resolve().parent
REV = "f81054f995b060f8348d20e7306e15889b70c786"
SPLIT_REV = "1a29cedd65a780696e40e2e099dd23d116d9ca39"
MODEL = "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"
OXFORD = "https://www.robots.ox.ac.uk/~vgg/data/"
ARCHIVES = {
    "cal.zip": (
        "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1",
        "331234750fc7f77520e50d9565e8b6907b03565e30320da1401130db08c61f91",
        "data/caltech-101",
    ),
    "dtd.tar.gz": (
        OXFORD + "dtd/download/dtd-r1.0.1.tar.gz",
        "e42855a52a4950a3b59612834602aa253914755c95b0cff9ead6d07395f8e205",
        "data",
    ),
    "pets.tar.gz": (
        OXFORD + "pets/data/images.tar.gz",
        "67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d",
        "data/oxford_pets",
    ),
}
SPLITS = {
    "caltech-101": (
        "Caltech101",
        "52ce83205ff8ff8a1a18119aad6376120ae35c36e783a984bc560cbf10e73fa5",
    ),
    "dtd": (
        "DescribableTextures",
        "f26ebeccd2b58e68d70f07a0dc39fe49bf7b69024bac34396b954dfd87969c38",
    ),
    "oxford_pets": (
        "OxfordPets",
        "d7f3ffe65b3919f95132e51422894ae18686b83c331fd8c0adcdc3dc2de6301e",
    ),
}


def download(path, url, expected):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path if path.exists() else path.with_suffix(path.suffix + ".part")
    if tmp != path:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "2",
                "--connect-timeout",
                "30",
                "--output",
                str(tmp),
                url,
            ],
            check=True,
        )
    with tmp.open("rb") as f:
        digest = (
            hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
            if path.suffix == ".json"
            else hashlib.file_digest(f, "sha256").hexdigest()
        )
    if digest != expected:
        raise ValueError(f"{tmp}: SHA-256 mismatch, check source before retrying")
    if tmp != path:
        tmp.replace(path)
    print("Verified", path, flush=True)
    return path


def prepare():
    os.chdir(ROOT)
    if not Path("upstream").exists():
        subprocess.run(
            [
                "git",
                "clone",
                "https://github.com/FereshteShakeri/FewShot-CLIP-Strong-Baseline.git",
                "upstream",
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", "upstream", "checkout", "--detach", REV], check=True
        )
    if (
        subprocess.check_output(
            ["git", "-C", "upstream", "rev-parse", "HEAD"], text=True
        ).strip()
        != REV
    ):
        raise ValueError("Unexpected upstream revision; use a fresh directory")
    for folder, (label, digest) in SPLITS.items():
        name = f"split_zhou_{label}.json"
        download(
            Path("data", folder, name),
            f"https://raw.githubusercontent.com/jusiro/CLIP-Conformal/{SPLIT_REV}/local_data/datasets/splits/{name}",
            digest,
        )
    download(
        "weights/RN50.pt",
        f"https://openaipublic.blob.core.windows.net/clip/models/{MODEL}/RN50.pt",
        MODEL,
    )
    for name, (url, digest, target) in ARCHIVES.items():
        archive = download(Path("downloads", name), url, digest)
        if name == "cal.zip":
            with zipfile.ZipFile(archive) as z:
                member = next(
                    n for n in z.namelist() if n.endswith("101_ObjectCategories.tar.gz")
                )
                with (
                    z.open(member) as stream,
                    tarfile.open(fileobj=stream, mode="r|*") as tar,
                ):
                    tar.extractall(target, filter="data")
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(
                    target,
                    filter="data",
                    members=(
                        m
                        for m in tar
                        if m.isfile() and not Path(m.name).name.startswith("._")
                    ),
                )


if __name__ == "__main__":
    prepare()
