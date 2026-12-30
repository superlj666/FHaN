"""Small CPU tests. No dataset files or pretrained checkpoints are needed."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import extract as ex


class FeatureTests(unittest.TestCase):
    def test_food_cache(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "food-101" / "images" / "fruit"
            metadata = root / "food-101" / "meta"
            images.mkdir(parents=True)
            metadata.mkdir()
            (metadata / "train.json").write_text('{"fruit":["fruit/a"]}')
            Image.new("RGB", (18, 25), (255, 0, 0)).save(images / "a.jpg")
            task = "food-res"
            config = root / "training" / "config"
            config.mkdir(parents=True)
            (config / (task + ".json")).write_text(json.dumps({
                "labels_sha256": hashlib.sha256(b"[0]").hexdigest(),
            }))
            model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
            model.fc = torch.nn.Linear(3, 2)
            weights = root / "resnet50-11ad3fa6.pth"
            torch.save(model.state_dict(), weights)
            args = SimpleNamespace(task=task, raw=root, checkpoints=root, out=root / "cache",
                                   split="train-val", batch_size=1, device=torch.device("cpu"), workers=0)
            with (patch.object(ex, "HERE", root / "features"),
                  patch.dict(ex.REF["weights"], {weights.name: ex.digest(weights)}),
                  patch.dict(ex.REF["datasets"], {task: {"rows": {"train": 1, "test": 1}}}),
                  patch.dict(ex.SHAPES, {task: (3, 1)}),
                  patch("torchvision.models.resnet50", return_value=model)):
                ex.extract(args)
            x, y = torch.load(args.out / task / "train.pt", weights_only=True)
            self.assertEqual(x.shape, (1, 3))
            self.assertTrue(x[0, 0] > 2 and x[0, 1] < 0)
            self.assertEqual(y.tolist(), [0])

    def test_ledgar_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            (raw / "ledgar").mkdir()
            path = raw / "ledgar" / "validation-00000-of-00001.parquet"
            names = [str(i) for i in range(100)]
            meta = {"info": {"features": {"label": {"names": names}}}}
            table = pa.table({"text": ["a", "b"], "label": [50, 0]})
            pq.write_table(table.replace_schema_metadata({b"huggingface": json.dumps(meta).encode()}), path)
            spec = {"inputs": {"val": ex.digest(path)}}
            with patch.dict(ex.REF["datasets"], {"ledgar-bert": spec}):
                rows, classes, _ = ex.text_rows(raw, "ledgar-bert", ["val"])
                self.assertEqual(names, classes)
                self.assertEqual(rows, {"val": [("a", 50), ("b", 0)]})
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    ex.text_rows(raw, "ledgar-bert", ["val"])

    def test_office_partition(self):
        y = [0] * 9 + [1] * 16
        rng = np.random.default_rng(441)
        parts = ex.office_indices(y, rng)
        self.assertEqual([len(v) for v in parts.values()], [17, 4, 4])
        self.assertEqual(sorted(sum(parts.values(), [])), list(range(len(y))))
        self.assertEqual(parts, ex.office_indices(y, np.random.default_rng(441)))
        self.assertNotEqual(parts, ex.office_indices(y, rng))

    def test_bank_reassembly(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            path = raw / "bank-train.csv"
            with path.open("w", newline="") as f:
                out = csv.writer(f)
                out.writerow(("text", "category"))
                out.writerows((str(i), "ba"[i % 2]) for i in range(1006))
            spec = {"inputs": {path.name: ex.digest(path)}}
            with patch.dict(ex.REF["datasets"], {"bank-bert": spec}):
                rows, names, _ = ex.text_rows(raw, "bank-bert", ["train", "val"])
            self.assertEqual(names, ["a", "b"])
            self.assertEqual(len(rows["val"]), 1003)
            self.assertEqual(len(rows["train"]), 3)
            for part in rows.values():
                self.assertEqual(part, sorted(part, key=lambda p: int(p[0])))
            self.assertEqual(sorted(int(i) for i, _ in rows["train"] + rows["val"]), list(range(1006)))

    def test_shape_and_nonfinite(self):
        x, y = torch.zeros(2, 3), torch.tensor([0, 1])
        ex.check_features(x, y, 2, 3, 2)
        with self.assertRaises(ValueError):
            ex.check_features(x, y, 2, 3, 1)
        x[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            ex.check_features(x, y, 2, 3, 2)

    def test_two_phase_text_cache(self):
        from transformers import BertConfig, BertModel, BertTokenizerFast

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "bert"
            weights.mkdir()
            vocab = weights / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(weights)
            model = BertModel(BertConfig(vocab_size=6, hidden_size=8, num_hidden_layers=1,
                                         num_attention_heads=2, intermediate_size=16))
            model.save_pretrained(weights)
            inputs = root / "clinc-full.json"
            inputs.write_text(json.dumps({"train": [["hello", "b"], ["hello " * 65, "a"]],
                                          "val": [["hello", "a"]], "test": [["hello", "b"]]}))
            task = "clinc-bert"
            args = SimpleNamespace(task=task, raw=root, checkpoints=root, out=root / "cache",
                                   split="train-val", batch_size=2, device=torch.device("cpu"))
            spec = dict(rows={"train": 2, "val": 1, "test": 1}, truncated={"train": 1, "val": 0, "test": 0},
                        inputs={inputs.name: ex.digest(inputs)})
            config = root / "training" / "config"
            config.mkdir(parents=True)
            (config / (task + ".json")).write_text(json.dumps({
                "labels_sha256": hashlib.sha256(b"[1,0]").hexdigest(),
            }))
            hashes = {p.name: ex.digest(p) for p in weights.iterdir()}
            with (patch.object(ex, "HERE", root / "features"),
                  patch.dict(ex.REF, {"bert": hashes, "datasets": {task: spec}}),
                  patch.dict(ex.SHAPES, {task: (8, 2)})):
                ex.extract(args)
                dest = args.out / task
                self.assertFalse((dest / "test.pt").exists())
                self.assertEqual(set(json.loads((dest / "receipt.json").read_text())["splits"]), {"train", "val"})
                args.split = "test"
                ex.extract(args)
                receipt = json.loads((dest / "receipt.json").read_text())
                self.assertEqual(receipt["truncated"], spec["truncated"])
                self.assertEqual(set(receipt["splits"]), {"train", "val", "test"})
                x, y = torch.load(dest / "train.pt", map_location="cpu", weights_only=True)
                self.assertEqual(x.shape, (2, 8))
                self.assertEqual(y.tolist(), [1, 0])
                self.assertEqual(receipt["splits"]["test"]["sha256"], ex.digest(dest / "test.pt"))
                with self.assertRaises(FileExistsError):
                    args.split = "all"
                    ex.extract(args)


if __name__ == "__main__":
    unittest.main()
