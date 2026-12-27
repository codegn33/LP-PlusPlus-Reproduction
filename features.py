import os, sys, time, random, json, hashlib, contextlib
from pathlib import Path as P

root = P(__file__).resolve().parent
os.chdir(root)
sys.path[:0] = [str(root / "packages"), str(root / "upstream")]
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["MPLBACKEND"] = "Agg"
import numpy as np, torch, torchvision, yaml
from torchvision import transforms as T
from torchvision.transforms import functional as F
from concurrent.futures import ThreadPoolExecutor
from datasets import build_dataset
from datasets.utils import read_image
from utils import clip_classifier
import clip

for folder in ["cache", "results", "logs", "figures", "evidence"]:
    P(folder).mkdir(exist_ok=True)
names = ["caltech101", "dtd", "oxford_pets"]
cfg = yaml.safe_load(P("upstream/configs/base.yaml").read_text())


def save(obj, f):
    f = P(f)
    q = f.with_suffix(".tmp")
    torch.save(obj, q)
    q.replace(f)


def weights():
    p = P("weights/RN50.pt")
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"
    )
    model, pre = clip.load(str(p))
    model.eval()
    return model, pre


@torch.no_grad()
def extract(ds):
    start = time.time()
    model, pre = weights()
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    pool = ThreadPoolExecutor(6)

    def transform(z):
        im, box, flip = z
        im = F.resized_crop(im, *box, [224, 224], T.InterpolationMode.BICUBIC)
        if flip:
            im = F.hflip(im)
        return pre.transforms[-1](F.to_tensor(im))

    def encode(rows, bs, train=False):
        # PyTorch DataLoader assigns each complete batch to one worker. Reproduce
        # its per-worker torch seed while decoding on a small Windows thread pool.
        it = iter(
            torch.utils.data.DataLoader(
                list(range(len(rows))), batch_size=bs, shuffle=train, num_workers=0
            )
        )
        output = []
        labels = []
        order = []
        for b, idx in enumerate(it):
            batch = [rows[i] for i in idx.tolist()]
            ims = list(pool.map(read_image, [r.impath for r in batch]))
            order.extend([r.impath for r in batch])
            if train:
                assert b < 8
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(it._base_seed + b)
                    params = [
                        (
                            im,
                            T.RandomResizedCrop.get_params(
                                im, (0.5, 1.0), (0.75, 4 / 3)
                            ),
                            torch.rand(1).item() < 0.5,
                        )
                        for im in ims
                    ]
                x = torch.stack(list(pool.map(transform, params)))
            else:
                x = torch.stack(list(pool.map(pre, ims)))
            output.append(model.encode_image(x.cuda()).cpu())
            labels.extend([r.label for r in batch])
        return torch.cat(output), torch.tensor(labels), order

    for name in ds:
        data = build_dataset(name, "data", 1)
        d = P("cache", name)
        d.mkdir(exist_ok=True)
        if not (d / "test.pt").exists():
            text = clip_classifier(data.classnames, data.template, model)
            test, y, order = encode(data.test, 100)
            test = test.cuda()
            test /= test.norm(dim=-1, keepdim=True)
            save((test.cpu(), y, text.cpu(), order, data.classnames), d / "test.pt")
            print(
                name,
                len(y),
                "zero-shot",
                int(((test @ text).argmax(1).cpu() == y).sum()),
                flush=True,
            )
        for k in [1, 2, 4, 8, 16]:
            for seed in range(1, 11):
                f = d / f"{k}_{seed}.pt"
                if f.exists():
                    continue
                random.seed(seed)
                torch.manual_seed(seed)
                tr = data.generate_fewshot_dataset_(k, "train")
                va = data.generate_fewshot_dataset_(k, "val")
                out = (encode(tr, 256, True), encode(va, 256))
                save(out, f)
                print(
                    time.strftime("%H:%M:%S"),
                    name,
                    k,
                    seed,
                    len(tr),
                    len(set(out[1][2])),
                    round(time.time() - start, 1),
                    "s",
                    round(torch.cuda.max_memory_allocated() / 2**20),
                    "MiB",
                    flush=True,
                )
    pool.shutdown()


if __name__ == "__main__":
    extract(sys.argv[1:] or names)
