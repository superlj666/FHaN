"""Build frozen feature caches from local datasets and local checkpoints."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference.json").read_text())
SHAPES = {
    "c100-linear": (768, 100),
    "food-res": (2048, 101),
    "office-vit": (768, 65),
    "clinc-bert": (768, 150),
    "bank-bert": (768, 77),
    "ledgar-bert": (768, 100),
}
DOMAINS = ("art", "clipart", "product", "realworld")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Source SHA-256 mismatch: {path}")


def stratified_indices(labels, count, seed=441):
    """BANKING77 validation rows in original file order, with stable quota ties."""
    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    expected = np.array([len(g) for g in groups]) * (count / len(labels))
    quota = expected.astype(int)
    quota[np.argsort(quota - expected, kind="stable")[:count - sum(quota)]] += 1
    rng = np.random.default_rng(seed)
    return sorted(int(i) for g, n in zip(groups, quota) for i in rng.permutation(g)[:n])


def office_indices(targets, rng):
    """Use a single RNG in domain order. Group the output by domain and class."""
    result = {"train": [], "val": [], "test": []}
    y = np.asarray(targets)
    for label in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == label))
        n = max(1, len(ids) // 5)
        for split, selected in zip(result, (ids[2*n:], ids[:n], ids[n:2*n])):
            result[split].extend(selected.tolist())
    return result


def vision_inputs(raw, task, splits, transform):
    from torch.utils.data import ConcatDataset, Subset
    from torchvision.datasets import CIFAR100, Food101, ImageFolder

    if task == "c100-linear":
        sets = {s: CIFAR100(raw, train=s == "train", transform=transform) for s in splits}
        return sets, {"labels": sets[splits[0]].classes, "quantization": "FP16 then FP32"}
    if task == "food-res":
        # The user supplies the extracted tree. Record the actual split metadata.
        sources = {s: digest(raw / "food-101" / "meta" / (s + ".json")) for s in splits}
        sets = {s: Food101(raw, split=s, transform=transform) for s in splits}
        return sets, {"labels": sets[splits[0]].classes, "metadata_sha256": sources}

    root = raw / "OfficeHomeDataset_10072016"
    folders = {p.name.lower().replace(" ", "").replace("_", ""): p
               for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")}
    datasets = [ImageFolder(folders[d], transform=transform) for d in DOMAINS]
    if len(datasets[0].classes) != 65 or any(d.classes != datasets[0].classes for d in datasets):
        raise ValueError("Expected the same 65 Office-Home classes in each domain")
    rng = np.random.default_rng(441)
    pieces = {s: [] for s in splits}
    domains = {s: [] for s in splits}
    for i, dataset in enumerate(datasets):
        indices = office_indices(dataset.targets, rng)
        for s in splits:
            pieces[s].append(Subset(dataset, indices[s]))
            domains[s].extend([i] * len(indices[s]))
    return {s: ConcatDataset(v) for s, v in pieces.items()}, {
        "domains": domains, "labels": datasets[0].classes,
    }


def vision_features(args, splits):
    from torchvision import models, transforms
    from torch.utils.data import DataLoader

    if args.task == "food-res":
        name, arch, head = "resnet50-11ad3fa6.pth", models.resnet50, "fc"
    else:
        name, arch, head = "vit_b_16-c867db91.pth", models.vit_b_16, "heads"
    path = args.checkpoints / name
    check(path, REF["weights"][name])
    model = arch(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    setattr(model, head, torch.nn.Identity())
    model.requires_grad_(False).eval().to(args.device)
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    datasets, meta = vision_inputs(args.raw, args.task, splits, transform)
    meta.update(checkpoint=name, checkpoint_sha256=REF["weights"][name],
                preprocess="RGB 224x224 bicubic, ImageNet normalization")
    for split, dataset in datasets.items():
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                            shuffle=False, pin_memory=args.device.type == "cuda")
        chunks, labels = [], []
        for images, y in loader:
            x = model(images.to(args.device, non_blocking=True)).cpu()
            if args.task == "c100-linear":
                # The original CIFAR cache stored half-precision activations.
                x = x.half().float()
            chunks.append(x)
            labels.append(y)
        yield split, torch.cat(chunks), torch.cat(labels), meta


def text_rows(raw, task, splits):
    sources = REF["datasets"][task]["inputs"]
    if task == "ledgar-bert":
        import pyarrow.parquet as pq

        rows, names = {}, None
        for s in splits:
            key = "validation" if s == "val" else s
            path = raw / "ledgar" / (key + "-00000-of-00001.parquet")
            check(path, sources[s])
            table = pq.read_table(path)
            info = json.loads(table.schema.metadata[b"huggingface"])["info"]
            labels = info["features"]["label"]["names"]
            if len(set(labels)) != 100 or (names is not None and labels != names):
                raise ValueError("Inconsistent LEDGAR class mapping")
            names = labels
            rows[s] = list(zip(table["text"].to_pylist(), table["label"].to_pylist()))
        return rows, names, {s: sources[s] for s in splits}

    if task == "clinc-bert":
        path = raw / "clinc-full.json"
        check(path, sources[path.name])
        obj = json.loads(path.read_text(encoding="utf-8"))
        rows = {s: obj[s] for s in splits}  # In-scope keys only.
        names = sorted({label for _, label in obj["train"]})
        inputs = sources
    else:
        def read_csv(s):
            path = raw / f"bank-{s}.csv"
            check(path, sources[path.name])
            inputs[path.name] = sources[path.name]
            with path.open(encoding="utf-8", newline="") as f:
                return [(r["text"], r["category"]) for r in csv.DictReader(f)]

        rows, inputs = {}, {}
        train = read_csv("train")
        names = sorted({label for _, label in train})
        if "train" in splits:
            val = set(stratified_indices([names.index(label) for _, label in train], 1003))
            rows["train"] = [r for i, r in enumerate(train) if i not in val]
            rows["val"] = [r for i, r in enumerate(train) if i in val]
        if "test" in splits:
            rows["test"] = read_csv("test")
    mapping = {name: i for i, name in enumerate(names)}
    return {s: [(t, mapping[y]) for t, y in rows[s]] for s in splits}, names, inputs


def encode_text(rows, tokenizer, model, batch_size, device):
    chunks, labels, truncated = [], [], 0
    for i in range(0, len(rows), batch_size):
        words, y = zip(*rows[i:i + batch_size])
        ids = tokenizer(list(words), add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
        truncated += sum(len(row) > 64 for row in ids)
        tokens = tokenizer(list(words), padding=True, truncation=True, max_length=64,
                           return_tensors="pt").to(device)
        chunks.append(model(**tokens).last_hidden_state[:, 0, :].cpu())
        labels.extend(y)
    return torch.cat(chunks), torch.tensor(labels), truncated


def text_features(args, splits):
    from transformers import BertModel, BertTokenizerFast, __version__

    root = args.checkpoints / "bert"
    for name, expected in REF["bert"].items():
        check(root / name, expected)
    tokenizer = BertTokenizerFast.from_pretrained(root, local_files_only=True)
    model = BertModel.from_pretrained(root, local_files_only=True, use_safetensors=True)
    model.requires_grad_(False).eval().to(args.device)
    datasets, names, inputs = text_rows(args.raw, args.task, splits)
    meta = dict(checkpoint="google-bert/bert-base-uncased@86b5e0934494bd15c9632b12f734a8a67f723594",
                checkpoint_sha256=REF["bert"]["model.safetensors"], checkpoint_files=REF["bert"],
                inputs=inputs, labels=names, transformers=__version__, max_length=64,
                pooling="last hidden state CLS", truncated={})
    for split, rows in datasets.items():
        x, y, n = encode_text(rows, tokenizer, model, args.batch_size, args.device)
        if n != REF["datasets"][args.task]["truncated"][split]:
            raise ValueError(f"{split}: unexpected number of truncated sequences ({n})")
        meta["truncated"][split] = n
        yield split, x, y, meta


def check_features(x, y, rows, width, classes):
    if x.shape != (rows, width) or y.shape != (rows,) or not torch.isfinite(x).all():
        raise ValueError(f"Invalid features/labels: {x.shape}, {y.shape}")
    if y.dtype != torch.long or y.min() < 0 or y.max() >= classes:
        raise ValueError("Unexpected label dtype or class ID")


def check_order(task, labels):
    pool = labels["train"]
    if task in ("office-vit", "bank-bert"):
        pool = pool + labels["val"]
    expected = json.loads((HERE.parent / "training" / "config" / f"{task}.json").read_text())
    actual = hashlib.sha256(json.dumps(pool, separators=(",", ":")).encode()).hexdigest()
    if actual != expected["labels_sha256"]:
        raise ValueError(f"{task}: training label order differs from the archived partitions")
    return actual


@torch.inference_mode()
def extract(args):
    task = args.task
    dest = args.out / task
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "receipt.json"
    existing = json.loads(receipt.read_text()) if receipt.exists() else {}
    counts = REF["datasets"][task]["rows"]
    splits = [s for s in counts if args.split == "all" or (s == "test") == (args.split == "test")]
    if args.split == "test" and set(existing.get("splits", {})) != set(counts) - {"test"}:
        raise ValueError("Complete --split train-val first using the same output directory")
    if any((dest / f"{s}.pt").exists() for s in splits) or (existing and args.split != "test"):
        raise FileExistsError(f"Refusing to overwrite an existing feature split in {dest}")
    for s, metadata in existing.get("splits", {}).items():
        check(dest / f"{s}.pt", metadata["sha256"])

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = text_features if task.endswith("-bert") else vision_features
    result = dict(task=task, torch=str(torch.__version__), batch_size=args.batch_size, splits={})
    labels = {}
    with TemporaryDirectory(dir=dest) as temporary:
        tmp = Path(temporary)
        for s, x, y, meta in source(args, splits):
            check_features(x, y, counts[s], *SHAPES[task])
            if len(meta["labels"]) != SHAPES[task][1]:
                raise ValueError("Unexpected class mapping size")
            result.update(meta)
            labels[s] = y.tolist()
            path = tmp / f"{s}.pt"
            torch.save((x.float().contiguous(), y.long().contiguous()), path)
            result["splits"][s] = dict(rows=len(y), sha256=digest(path),
                                       class_counts=dict(sorted(Counter(labels[s]).items())))
            print(f"{task} {s}: {tuple(x.shape)}", flush=True)
        if "train" in splits:
            result["labels_sha256"] = check_order(task, labels)
        else:
            for key, value in existing.items():
                if key in ("splits", "inputs", "truncated", "domains", "metadata_sha256"):
                    result[key] = {**value, **result[key]}
                elif key == "labels_sha256":
                    result[key] = value
                elif value != result[key]:
                    raise ValueError(f"Training and test metadata differ for {key}")
        (tmp / receipt.name).write_text(json.dumps(result, indent=2) + "\n")
        for s in splits:
            (tmp / f"{s}.pt").rename(dest / f"{s}.pt")
        (tmp / receipt.name).replace(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=SHAPES, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train-val", "test", "all"), default="train-val")
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 192 if args.task.endswith("-bert") else (512 if args.task == "c100-linear" else 128)
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Batch size must be positive and workers nonnegative")
    extract(args)
