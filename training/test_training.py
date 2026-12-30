"""CPU integration checks on synthetic features. No benchmark accuracy is inferred here."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO

from train import (
    ANCHOR,
    VARIANTS,
    SWEEP,
    load_protocol,
    make_job,
    save,
    digest,
    compact,
    optimizers,
    torch,
    s4,
    s6,
    verify_features,
    tune,
    validate_lock,
    read,
)
from benchmark import benchmark


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.features = self.root / "features"
        torch.set_num_threads(1)

    def fixture(self, task, setting=ANCHOR):
        cfg, files = load_protocol(task)
        group = cfg["settings"][setting]
        meta = group["seeds"]["101"]
        clients = group["clients"]
        group["local"] = local = 12
        spec = replace(s6.TASKS[task], width=24, classes=8, clients=clients)
        n = clients * local
        split = files[meta["split"]]
        split["train"] = [list(range(i, i + local)) for i in range(0, n, local)]
        split["validation"] = [] if task in ("ledgar-bert", "clinc-bert") else list(range(n, n + 24))
        split["unused"] = []
        split["hash"] = meta["partition_sha256"] = s4.runner.split_hash(split["train"], split["validation"])
        torch.manual_seed(101)
        w = torch.nn.Linear(spec.width, spec.classes, bias=False).weight
        meta["initialization_sha256"] = digest(w.detach().numpy().tobytes())
        root = self.features / task
        root.mkdir(parents=True)
        cfg["valid_rows"] = 24
        cfg["features"] = {}
        labels = []
        for name in ("train", "val") if task != "food-res" else ("train",):
            rows = (n + 24 if task == "food-res" else n) if name == "train" else 24
            y = torch.arange(rows) % spec.classes
            if name == "train" or task in ("bank-bert", "office-vit"):
                labels.extend(y.tolist())
            path = root / (name + ".pt")
            torch.save((torch.randn(rows, spec.width) * 0.2, y), path)
            cfg["features"][name] = dict(rows=rows, sha256=digest(path.read_bytes()))
        cfg["labels_sha256"] = digest(compact(labels))
        save(root / "receipt.json", {"splits": cfg["features"]})
        receipt = verify_features(self.features, task, cfg, "smoke", True)
        return spec, cfg, files, receipt

    def test_operators(self):
        for task, setting, arms in [
            ("ledgar-bert", ANCHOR, None),
            ("bank-bert", ANCHOR, ["warm_1col"]),
            ("food-res", "m_20", SWEEP),
        ]:
            spec, cfg, files, receipt = self.fixture(task, setting)
            with s4.replace(s6, "TASKS", s6.TASKS | {task: spec}):
                for arm in arms or [*cfg["methods"], *VARIANTS]:
                    with self.subTest(task=task, arm=arm):
                        source = "warm_1col" if arm in VARIANTS else arm
                        job = make_job(
                            task,
                            cfg,
                            files,
                            self.root,
                            receipt,
                            setting,
                            arm,
                            101,
                            cfg["methods"][source]["selection"],
                            "smoke",
                        )
                        dest = self.root / job["id"]
                        optimizers.run(job, dest, "cpu", features=self.features, inputs_root=self.root)
                        self.assertEqual(
                            json.loads((dest / "status.json").read_text()),
                            {"status": "complete", "rounds": 2},
                        )

    def test_validation_then_final(self):
        # A complete two-stage screen must run without any test file.
        task, arm = "ledgar-bert", "fedavg"
        spec, cfg, files, receipt = self.fixture(task)
        group = cfg["settings"][ANCHOR]
        for seed in (102, 103):
            meta = group["seeds"][str(seed)]
            split = files[meta["split"]]
            split["train"] = files[group["seeds"]["101"]["split"]]["train"]
            split["hash"] = meta["partition_sha256"] = s4.runner.split_hash(split["train"], [])
            torch.manual_seed(seed)
            w = torch.nn.Linear(spec.width, spec.classes, bias=False).weight
            meta["initialization_sha256"] = digest(w.detach().numpy().tobytes())
        args = SimpleNamespace(out=self.root, features=self.features, device="cpu")
        with s4.replace(s6, "TASKS", s6.TASKS | {task: spec}), redirect_stdout(StringIO()):
            tune(args, task, cfg, files, receipt, arm)
            lock = read(self.root / "locks" / task / f"{arm}.json")
            validate_lock(cfg["methods"][arm], lock, cfg["valid_rows"])
            self.assertEqual(len(list((self.root / "validation").rglob("rounds.csv"))), 24)
            folder = self.features / task
            test = folder / "test.pt"
            torch.save((torch.randn(24, spec.width), torch.arange(24) % spec.classes), test)
            receipt["test"] = dict(rows=24, sha256=digest(test.read_bytes()))
            cfg["features"] = receipt
            (folder / "receipt.json").write_text(json.dumps({"splits": receipt}))
            selected = verify_features(self.features, task, cfg, "run", True)
            job = make_job(task, cfg, files, self.root, selected, ANCHOR, arm, 101, lock, "run")
            dest = self.root / job["id"]
            optimizers.run(job, dest, "cpu", features=self.features, inputs_root=self.root)
            self.assertEqual(read(dest / "status.json"), {"status": "complete", "rounds": 200})

    def test_timing_kernels(self):
        for task in ("clinc-bert", "food-res"):
            spec, cfg, files, receipt = self.fixture(task)
            with s4.replace(s6, "TASKS", s6.TASKS | {task: spec}):
                for arm in SWEEP:
                    with self.subTest(task=task, arm=arm):
                        job = make_job(
                            task,
                            cfg,
                            files,
                            self.root,
                            receipt,
                            ANCHOR,
                            arm,
                            101,
                            cfg["methods"][arm]["selection"],
                            "timing",
                        )
                        rows = benchmark(job, torch.device("cpu"), self.root, self.features)["rounds"]
                        self.assertEqual(sum(not r["warmup"] for r in rows), 10)
                        self.assertTrue(all(len(r["client_ns"]) == 10 for r in rows))


if __name__ == "__main__":
    unittest.main()
