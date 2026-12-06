import numpy as np
import pandas as pd
import timm
import torch
from torch import nn

from .config import IMAGE_ENCODER, MASS_SCALE, MAX_TEXT_LENGTH, TARGET_SCALE, TrainConfig
from .dataset import BertCollator, collate_batch, make_loader, read_dishes
from .utils import load_checkpoint, model_device, read_tokenizer, regression_head, restore_bert


class _CompanionRegressor(nn.Module):
    def __init__(self, ingredient_count, *, density):
        super().__init__()
        self.image_encoder = timm.create_model(IMAGE_ENCODER, pretrained=False, num_classes=0)
        self.text_encoder = nn.Sequential(nn.Linear(ingredient_count, 128), nn.SiLU())
        self.image_projection = nn.Linear(self.image_encoder.num_features, 128)
        self.text_projection = nn.Linear(128, 128)
        self.classifier = regression_head()
        self.mass_head = nn.Linear(128, 1)
        self.density = density

    def forward(self, image, ingredients):
        visual = self.image_projection(self.image_encoder(image))
        textual = self.text_projection(self.text_encoder(ingredients))
        result = self.classifier(torch.cat([visual, textual], dim=1)).squeeze(-1)
        mass = self.mass_head(visual).squeeze(-1)
        if self.density:
            result = nn.functional.softplus(mass) * nn.functional.softplus(result)
            result = result * (MASS_SCALE / TARGET_SCALE)
        return result, mass


class _IngredientCollator:
    def __init__(self, vocabulary):
        self.index = {key: column for column, key in enumerate(vocabulary)}

    def __call__(self, samples):
        bag = torch.zeros(len(samples), len(self.index))
        for row, sample in enumerate(samples):
            columns = [
                self.index[key] for key in sample["ingredient_ids"].split(";") if key in self.index
            ]
            bag[row, columns] = 1
        return collate_batch(samples, bag)


@torch.inference_mode()
def _predict(model, collator, checkpoint, rows, cfg, device):
    loader = make_loader(
        rows, data_dir=cfg.data_dir, image_config=checkpoint["image_config"],
        collate=collator, seed=cfg.seed, batch_size=16, workers=0,
        training=False, pin_memory=device.type == "cuda",
    )
    model.to(device).eval()
    ids, outputs = [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        text = batch["text"]
        if isinstance(text, torch.Tensor):
            text = text.to(device, non_blocking=True)
        else:
            text = {key: value.to(device, non_blocking=True) for key, value in text.items()}
        original, _ = model(images, text)
        reflected, _ = model(images.flip(-1), text)
        prediction = (original + reflected) / 2 * TARGET_SCALE
        outputs.append(prediction.cpu().numpy())
        ids.extend(batch["dish_id"])
    return pd.Series(np.concatenate(outputs), index=pd.Index(ids, name="dish_id"))


def _companion_predictions(cfg, rows, device):
    artifacts = cfg.checkpoint.parent

    def predict(name, *, density=False):
        checkpoint = load_checkpoint(artifacts / f"calorie_{name}.pt")
        vocabulary = checkpoint["ingredient_vocabulary"]
        model = _CompanionRegressor(len(vocabulary), density=density)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True, assign=True)
        return _predict(model, _IngredientCollator(vocabulary), checkpoint, rows, cfg, device)

    balanced = (predict("balanced") + predict("balanced_full")) / 2
    predictions = pd.concat([
        predict("local_full"), predict("density_full", density=True),
        predict("augmented"), predict("ema"), balanced,
    ], axis=1)
    weights = np.array([0.1183875, 0.078925, 0.0845625, 0.169125, 0.369]) / 0.82
    return ((predictions.clip(lower=0) + 1).pow(-0.5) @ weights).pow(-2) - 1


def evaluate_test(cfg: TrainConfig):
    """Evaluate the fixed BERT ensemble on every dish in the official test split."""
    rows, ingredient_names = read_dishes(cfg.data_dir, split="test")
    device = model_device(cfg.device)
    checkpoint = load_checkpoint(cfg.checkpoint)
    tokenizer = read_tokenizer(cfg.tokenizer_dir)
    model = restore_bert(checkpoint)
    collator = BertCollator(tokenizer, MAX_TEXT_LENGTH)
    reversed_rows = rows.assign(ingredients=rows["ingredient_ids"].map(
        lambda ids: ", ".join(ingredient_names[key] for key in reversed(ids.split(";")))
    ))
    original = _predict(model, collator, checkpoint, rows, cfg, device)
    reversed_order = _predict(model, collator, checkpoint, reversed_rows, cfg, device)
    bert = (original + reversed_order) / 2
    other = _companion_predictions(cfg, rows, device).loc[bert.index]
    prediction = (
        0.24 * (bert.clip(lower=0) + 1).pow(3)
        + 0.76 * (other.clip(lower=0) + 1).pow(3)
    ).pow(1 / 3) - 1
    results = rows.set_index("dish_id").join(prediction.rename("predicted_calories"), validate="one_to_one")
    if len(results) != len(bert) or not np.isfinite(results["predicted_calories"]).all():
        raise ValueError("Incomplete or non-finite predictions")
    results["error"] = results["predicted_calories"] - results["total_calories"]
    results["absolute_error"] = results["error"].abs()
    return results.reset_index()
