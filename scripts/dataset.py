import os

import numpy as np
import pandas as pd

from PIL import Image
import random

import timm
import torch
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

from functools import partial
from transformers import AutoTokenizer

from scripts.config import Config

class DishDataset(Dataset):
    def __init__(self, df, transforms, config,
                 train=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.config = config
        self.img_dir = os.path.join(config.DATA_DIR, config.IMG_DIR)
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        ingr = row["ingredients"].split(", ")
        if self.train:
            random.shuffle(ingr)
        text = ", ".join(ingr)

        img_path = os.path.join(self.img_dir, str(row["dish_id"]), "rgb.png")
        image = Image.open(img_path).convert("RGB")
        image = self.transforms(image=np.array(image))["image"]

        return {
            "label": float(row["target"]),            # kcal per 100 g
            "mass": float(row["total_mass"]),         # g
            "calories": float(row["total_calories"]), # kcal
            "image": image,
            "text": text,
            "image_path": img_path,
        }

def collate_fn(batch, tokenizer, max_length=128):
    tokenized_input = tokenizer([item["text"] for item in batch], 
                    return_tensors="pt",
                    padding=True,
                    max_length=max_length,
                    truncation=True)
    
    to_tensor = lambda k: torch.tensor([item[k] for item in batch], dtype=torch.float32)

    return {
        "label": to_tensor("label"),
        "mass": to_tensor("mass"),
        "calories": to_tensor("calories"),
        "image": torch.stack([item["image"] for item in batch]),
        "input_ids": tokenized_input["input_ids"],
        "attention_mask": tokenized_input["attention_mask"],
    }

def get_transforms(config, ds_type="train"):
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
    # h, w = cfg.input_size[1], cfg.input_size[2]
    h, w = config.IMG_HEIGHT, config.IMG_WIDTH

    if ds_type == "train":
        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            # A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.15, contrast=0.15,
                          saturation=0.1, hue=0.0, p=0.5),
            A.Normalize(mean=cfg.mean, std=cfg.std),
            ToTensorV2(),
        ])

    return A.Compose([
        A.Resize(h, w),
        A.Normalize(mean=cfg.mean, std=cfg.std),
        ToTensorV2(),
    ])