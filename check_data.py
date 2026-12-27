from pathlib import Path as P
import os, sys, json, shutil, hashlib, collections

root = P(__file__).resolve().parent
os.chdir(root)
spec = {
    "caltech101": ("caltech-101", "Caltech101", "101_ObjectCategories"),
    "dtd": ("dtd", "DescribableTextures", "images"),
    "oxford_pets": ("oxford_pets", "OxfordPets", "images"),
}
for name, (d, n, folder) in spec.items():
    f = P("data", d, f"split_zhou_{n}.json")
    if not f.is_file():
        raise FileNotFoundError("Run python fetch.py first: " + str(f))
    s = json.loads(f.read_bytes())
    seen = set()
    print(name, hashlib.sha256(f.read_bytes()).hexdigest())
    for key in ("train", "val", "test"):
        paths = {q[0] for q in s[key]}
        counts = collections.Counter(i[1] for i in s[key])
        miss = [x for x in paths if not (f.parent / folder / x).is_file()]
        print(
            key,
            len(paths),
            len(counts),
            min(counts.values()),
            "overlap",
            len(paths & seen),
            "missing",
            len(miss),
            miss[:1],
        )
        assert not miss and not paths & seen and len(paths) == len(s[key])
        seen |= paths
