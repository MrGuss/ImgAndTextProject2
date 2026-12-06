import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import timm
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .config import (
    IMAGE_CONFIG, IMAGE_ENCODER, MASS_SCALE, MAX_TEXT_LENGTH, TARGET_SCALE,
    TrainConfig,
)
from .dataset import BertCollator, make_loader, read_dishes, split_training_rows


def regression_head():
    return nn.Sequential(
        nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(),
        nn.Dropout(0.1), nn.Linear(128, 1),
    )


class BertCalorieRegressor(nn.Module):
    def __init__(self, text_settings):
        super().__init__()
        self.image_encoder = timm.create_model(IMAGE_ENCODER, pretrained=False, num_classes=0)
        settings = text_settings.copy()
        self.text_encoder = AutoModel.from_config(
            AutoConfig.for_model(settings.pop("model_type"), **settings)
        )
        self.image_projection = nn.Linear(self.image_encoder.num_features, 128)
        self.text_projection = nn.Linear(self.text_encoder.config.hidden_size, 128)
        self.classifier = regression_head()
        self.mass_head = nn.Linear(128, 1)

    def forward(self, image, text):
        visual = self.image_projection(self.image_encoder(image))
        tokens = self.text_encoder(**text).last_hidden_state
        mask = text["attention_mask"].unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        fused = torch.cat([visual, self.text_projection(pooled)], dim=1)
        return self.classifier(fused).squeeze(-1), self.mass_head(visual).squeeze(-1)


def model_device(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def read_tokenizer(tokenizer_dir):
    return AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)


def restore_bert(checkpoint):
    model = BertCalorieRegressor(checkpoint["text_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True, assign=True)
    return model


def seed_training(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary_path = Path(file.name)
        try:
            torch.save(payload, file)
            file.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _initialize_bert(cfg):
    text_checkpoint = load_checkpoint(cfg.text_init)
    model = BertCalorieRegressor(text_checkpoint["text_config"])
    image_checkpoint = load_checkpoint(cfg.image_init)
    for name, source in (
        ("image_encoder", image_checkpoint),
        ("text_encoder", text_checkpoint),
        ("text_projection", text_checkpoint),
    ):
        prefix = f"{name}."
        module_state = {
            key.removeprefix(prefix): value
            for key, value in source["model_state_dict"].items() if key.startswith(prefix)
        }
        getattr(model, name).load_state_dict(module_state)
    return model


def _run_epoch(model, loader, device, optimizer=None, averaged_model=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            text = {key: value.to(device, non_blocking=True) for key, value in batch["text"].items()}
            targets = batch["calories"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=training and device.type == "cuda",
            ):
                predictions, mass_predictions = model(images, text)
            predictions = predictions.float()
            if training:
                errors = targets / TARGET_SCALE - predictions
                weights = 1 + 0.35 * (targets / 300).clamp(0, 3)
                calorie_loss = (weights * (errors.abs() + 0.04 * errors)).mean()
                mass_targets = batch["mass"].to(device, non_blocking=True) / MASS_SCALE
                mass_loss = nn.functional.l1_loss(mass_predictions.float(), mass_targets)
                (calorie_loss + 0.7 * mass_loss).backward()
                optimizer.step()
                averaged_model.update_parameters(model)

            error_kcal = predictions.detach() * TARGET_SCALE - targets
            totals += torch.stack([error_kcal.abs().sum(), error_kcal.square().sum()])
            count += targets.numel()
    mae, mse = (totals / count).tolist()
    return {"mae": mae, "rmse": mse ** 0.5}


def _fit(model, phase, cfg, device, tokenizer, ingredient_names, rows, validation_rows, output):
    model.to(device)
    loader_settings = dict(
        data_dir=cfg.data_dir, image_config=IMAGE_CONFIG, batch_size=cfg.batch_size,
        workers=cfg.num_workers, pin_memory=device.type == "cuda",
    )
    train_loader = make_loader(
        rows, **loader_settings, training=True, seed=cfg.seed,
        collate=BertCollator(tokenizer, MAX_TEXT_LENGTH, ingredient_names, phase.ingredient_shuffle),
    )
    validation_loader = None
    if validation_rows is not None:
        validation_loader = make_loader(
            validation_rows, **loader_settings, training=False, seed=cfg.seed + 1,
            collate=BertCollator(tokenizer, MAX_TEXT_LENGTH),
        )

    optimizer = AdamW([
        {"params": model.text_encoder.parameters(), "lr": phase.text_lr},
        {"params": model.image_encoder.parameters(), "lr": phase.image_lr},
        {"params": model.text_projection.parameters(), "lr": phase.head_lr},
        {"params": model.image_projection.parameters(), "lr": phase.head_lr},
        {"params": model.classifier.parameters(), "lr": phase.head_lr},
        {"params": model.mass_head.parameters(), "lr": phase.head_lr},
    ], weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=phase.epochs)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99), use_buffers=True)
    history = []
    best = None
    val_count = 0 if validation_loader is None else len(validation_loader.dataset)
    print(f"device={device} train={len(train_loader.dataset)} val={val_count}")
    for epoch in range(1, phase.epochs + 1):
        train_metrics = _run_epoch(model, train_loader, device, optimizer, ema)
        val_metrics = (
            _run_epoch(ema.module, validation_loader, device) if validation_loader is not None else None
        )
        scheduler.step()
        if not all(np.isfinite(list((val_metrics or train_metrics).values()))):
            raise FloatingPointError(f"Non-finite metrics at epoch {epoch}")
        result = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(result)
        log = f"epoch={epoch:02d}/{phase.epochs:02d} train MAE={train_metrics['mae']:.2f} kcal"
        if val_metrics is not None:
            log += f" | val MAE={val_metrics['mae']:.2f} kcal | val RMSE={val_metrics['rmse']:.2f} kcal"
        print(log)
        if val_metrics is None:
            keep = epoch == phase.epochs
        else:
            keep = best is None or val_metrics["mae"] < best["val"]["mae"]
        if keep:
            best = result
            save_checkpoint(output, {
                "model_state_dict": ema.module.state_dict(),
                "text_config": model.text_encoder.config.to_dict(),
                "image_config": IMAGE_CONFIG,
                "epoch": epoch,
                "val_metrics": val_metrics,
            })
    print(f"saved epoch={best['epoch']} checkpoint={output}")
    return history


def train(config_path: str | Path):
    cfg = TrainConfig.from_file(config_path)
    device = model_device(cfg.device)
    tokenizer = read_tokenizer(cfg.tokenizer_dir)
    full_train, ingredient_names = read_dishes(cfg.data_dir, split="train")
    training, validation = split_training_rows(full_train, cfg.validation_fraction, cfg.seed)
    seed_training(cfg.seed)
    validation_history = _fit(
        _initialize_bert(cfg), cfg.validation_phase, cfg, device, tokenizer, ingredient_names,
        training, validation, cfg.validation_checkpoint,
    )
    seed_training(cfg.seed)
    full_history = _fit(
        restore_bert(load_checkpoint(cfg.validation_checkpoint)), cfg.full_train_phase,
        cfg, device, tokenizer, ingredient_names, full_train, None, cfg.checkpoint,
    )
    return {"validation": validation_history, "full_train": full_history}
