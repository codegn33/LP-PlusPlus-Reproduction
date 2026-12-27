# Independent run with the real image encoder inside the original LP++ forward.
def main():
    from features import (
        weights,
        build_dataset,
        clip_classifier,
        torch,
        T,
        random,
        cfg,
        P,
        contextlib,
        np,
    )
    from datasets.utils import DatasetWrapper
    from methods import LinearProbe_P2
    from analyze import read

    model, pre = weights()
    name = "caltech101"
    data = build_dataset(name, "data", 1)
    aug = T.Compose(
        [
            T.RandomResizedCrop(
                224, scale=(0.5, 1), interpolation=T.InterpolationMode.BICUBIC
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            pre.transforms[-1],
        ]
    )

    def loader(rows, tf, train=False):
        return torch.utils.data.DataLoader(
            DatasetWrapper(rows, 224, tf, is_train=train),
            batch_size=256 if tf == aug or len(rows) == 100 else 100,
            shuffle=train,
            num_workers=1,
            pin_memory=True,
        )

    text = clip_classifier(data.classnames, data.template, model)
    with torch.no_grad():
        x = []
        y = []
        for images, labels in loader(data.test, pre):
            v = model.encode_image(images.cuda())
            v /= v.norm(dim=-1, keepdim=True)
            x.append(v)
            y.append(labels)
        test = torch.cat(x)
        label = torch.cat(y).cuda()
    xf, yf, tf, _, classes = torch.load("cache/caltech101/test.pt", weights_only=True)
    assert (
        torch.equal(test.cpu(), xf)
        and torch.equal(label.cpu(), yf)
        and torch.equal(tf, text.cpu())
    )
    print("Caltech101 | 1-shot | seed 1 | validation by real images")
    print("Exact match: 2465 test embeddings, labels and 100 text vectors")
    random.seed(1)
    torch.manual_seed(1)
    tr = data.generate_fewshot_dataset_(1, "train")
    va = data.generate_fewshot_dataset_(1, "val")
    saved = []
    hook = model.visual.register_forward_hook(
        lambda m, i, o: saved.append(o.detach().cpu().clone())
    )
    with (
        open("logs/recheck.log", "w") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        _, acc = LinearProbe_P2(dict(cfg, dataset=name, shots=1))(
            loader(tr, aug, True), loader(va, pre), test, label, text, model, classes
        )
    hook.remove()
    old = read("PP", name, 1, 1)
    cache = torch.load("cache/caltech101/1_1.pt", weights_only=True)
    assert all(torch.equal(o, v[0]) for o, v in zip(saved, cache)) and len(saved) == 2
    print("Exact match: 100 training and 100 validation embeddings")
    print("LP++ | 300 updates | batch size 256 | best on validation")
    print("Direct forward: %.6f%%   Cached forward: %.6f%%" % (acc, old["accuracy"]))
    assert abs(acc - old["accuracy"]) < 1e-8
    print("PASS: %d / 2465 correct" % (round(acc * 24.65)))


if __name__ == "__main__":
    main()
