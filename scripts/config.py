import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingPhase:
    epochs: int
    text_lr: float
    image_lr: float
    head_lr: float
    ingredient_shuffle: float


@dataclass(frozen=True)
class TrainConfig:
    data_dir: Path
    tokenizer_dir: Path
    image_init: Path
    text_init: Path
    validation_checkpoint: Path
    checkpoint: Path
    validation_phase: TrainingPhase
    full_train_phase: TrainingPhase
    seed: int
    validation_fraction: float
    batch_size: int
    device: str
    num_workers: int

    @classmethod
    def from_file(cls, path: str | Path):
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in (
            "data_dir", "tokenizer_dir", "image_init", "text_init", "validation_checkpoint", "checkpoint",
        ):
            values[key] = Path(values[key])
        values["validation_phase"] = TrainingPhase(**values["validation_phase"])
        values["full_train_phase"] = TrainingPhase(**values["full_train_phase"])
        return cls(**values)


IMAGE_ENCODER = "resnet18.a1_in1k"
IMAGE_CONFIG = {
    "input_size": (3, 256, 256),
    "mean": (0.485, 0.456, 0.406),
    "std": (0.229, 0.224, 0.225),
}
MAX_TEXT_LENGTH = 128
TARGET_SCALE = 100.0
MASS_SCALE = 200.0
