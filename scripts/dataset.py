import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, get_worker_info


def resolve_ingredients(dishes, ingredients):
    ingredient_rows = (
        dishes.set_index("dish_id")["ingredients"]
        .str.split(";")
        .explode()
        .rename("raw_id")
        .reset_index()
    )
    ids = ingredient_rows["raw_id"].str.extract(r"^ingr_(\d+)$", expand=False)

    ingredient_rows["id"] = ids.astype(int)
    ingredient_rows = ingredient_rows.merge(
        ingredients, on="id", how="left", sort=False, validate="many_to_one"
    )

    by_dish = ingredient_rows.groupby("dish_id", sort=False)
    resolved = dishes.rename(columns={"ingredients": "ingredient_ids"}).join(
        by_dish["ingr"].agg(", ".join).rename("ingredients"),
        on="dish_id",
        validate="one_to_one",
    )
    resolved["ingredient_count"] = resolved["dish_id"].map(by_dish.size())
    return resolved, ingredient_rows


def read_dishes(data_dir, *, split):
    dishes = pd.read_csv(data_dir / "dish.csv")
    selected = dishes.loc[dishes["split"].eq(split)]
    catalog = pd.read_csv(data_dir / "ingredients.csv")
    resolved, _ = resolve_ingredients(selected, catalog)
    names = {f"ingr_{row.id:010d}": row.ingr for row in catalog.itertuples(index=False)}
    return resolved, names


def make_transform(image_config, *, training, seed):
    _, height, width = image_config["input_size"]
    transforms = []
    if training:
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.93, 1.07), translate_percent=(-0.03, 0.03), rotate=(-12, 12),
                border_mode=cv2.BORDER_REFLECT_101, p=0.65,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.4),
        ])
    transforms.extend([
        A.LongestMaxSize(max_size_hw=(height, width)),
        A.PadIfNeeded(min_height=height, min_width=width, border_mode=cv2.BORDER_CONSTANT),
        A.Normalize(mean=image_config["mean"], std=image_config["std"]),
        ToTensorV2(),
    ])
    return A.Compose(transforms, seed=seed)


class DishDataset(Dataset):
    def __init__(self, rows, data_dir, transform):
        self.rows = rows.reset_index(drop=True)
        self.image_root = Path(data_dir) / "images"
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        dish = self.rows.iloc[index]
        path = self.image_root / dish.dish_id / "rgb.png"
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
        return {
            "dish_id": dish.dish_id,
            "image": self.transform(image=pixels)["image"],
            "ingredients": dish.ingredients,
            "ingredient_ids": dish.ingredient_ids,
            "calories": float(dish.total_calories),
            "mass": float(dish.total_mass),
        }


def collate_batch(samples, text):
    return {
        "dish_id": [sample["dish_id"] for sample in samples],
        "image": torch.stack([sample["image"] for sample in samples]),
        "text": text,
        "calories": torch.tensor([sample["calories"] for sample in samples], dtype=torch.float32),
        "mass": torch.tensor([sample["mass"] for sample in samples], dtype=torch.float32),
    }


class BertCollator:
    def __init__(self, tokenizer, max_length, ingredient_names=None, shuffle_prob=0.0):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.ingredient_names = ingredient_names
        self.shuffle_prob = shuffle_prob

    def __call__(self, samples):
        descriptions = []
        for sample in samples:
            description = sample["ingredients"]
            if self.shuffle_prob and random.random() < self.shuffle_prob:
                names = [self.ingredient_names[key] for key in sample["ingredient_ids"].split(";")]
                random.shuffle(names)
                description = ", ".join(names)
            descriptions.append(description)
        text = self.tokenizer(
            descriptions, padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt",
        )
        return collate_batch(samples, text)


def split_training_rows(dishes, fraction, seed):
    training = dishes.loc[dishes["split"].eq("train")]
    strata = pd.qcut(training["total_calories"], q=min(10, len(training)), duplicates="drop")
    if strata.isna().all():
        validation = training.sample(frac=fraction, random_state=seed)
    else:
        validation = training.groupby(strata, observed=True).sample(
            frac=fraction, random_state=seed
        )
    if validation.empty or len(validation) == len(training):
        size = min(max(round(len(training) * fraction), 1), len(training) - 1)
        validation = training.sample(n=size, random_state=seed)
    return training.drop(index=validation.index), validation


def seed_worker(worker_id):
    info = get_worker_info()
    info.dataset.transform.set_random_seed(info.seed)


def make_loader(rows, *, data_dir, image_config, collate, seed, batch_size, workers, training, pin_memory):
    dataset = DishDataset(rows, data_dir, make_transform(image_config, training=training, seed=seed))
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=training, num_workers=workers,
        collate_fn=collate, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed), pin_memory=pin_memory,
    )
