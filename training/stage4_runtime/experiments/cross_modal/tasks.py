"""Registered frozen-feature tasks for the cross-modal comparison."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    dataset: str
    encoder: str
    width: int
    classes: int
    holdout_per_class: int
    curve_batch: int
    clients: int = 30


TASKS = {
    "ledgar-bert": Task("ledgar", "bert", 768, 100, 0, 167),
    "food-res": Task("food101", "resnet50", 2048, 101, 60, 500),
    "clinc-bert": Task("clinc150", "bert", 768, 150, 0, 167),
    "office-vit": Task("officehome", "vitb16", 768, 65, 0, 500, clients=4),
    "bank-bert": Task("banking77", "bert", 768, 77, 0, 100),
}
