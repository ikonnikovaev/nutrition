import re

import timm
import torch
import torch.nn as nn

from transformers import AutoModel, AutoTokenizer
from torch.optim import AdamW
from torch.utils.data import DataLoader
from functools import partial

from scripts.config import Config
from scripts.dataset import DishDataset, get_transforms, collate_fn


def set_requires_grad(module, unfreeze_pattern="", verbose=False):
    if not unfreeze_pattern:
        for param in module.parameters():
            param.requires_grad = False
        return

    pattern = re.compile(unfreeze_pattern)

    for name, param in module.named_parameters():
        param.requires_grad = bool(pattern.search(name))

        if param.requires_grad and verbose:
            print(f"Unfrozen layer: {name}")


class MultimodalModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.text_model = AutoModel.from_pretrained(
            config.TEXT_MODEL_NAME
        )

        self.image_model = timm.create_model(
            config.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0
        )

        # Projection layers
        self.text_proj = nn.Linear(
            self.text_model.config.hidden_size,
            config.HIDDEN_DIM
        )

        self.image_proj = nn.Linear(
            self.image_model.num_features,
            config.HIDDEN_DIM
        )

        # Regression head
        self.regressor = nn.Sequential(
            # nn.Linear(config.HIDDEN_DIM * 2, config.HIDDEN_DIM),
            nn.Linear(config.HIDDEN_DIM * 2 + config.USE_MASS, config.HIDDEN_DIM),  # mass as a feature
            nn.LayerNorm(config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),

            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),
            nn.LayerNorm(config.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),

            nn.Linear(config.HIDDEN_DIM // 2, config.NUM_OUTPUTS),

            # Calorie density cannot be negative
            nn.Softplus()
        )

    def forward(self, input_ids, attention_mask, image, mass=None):

        text_features = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).last_hidden_state[:, 0, :]

        image_features = self.image_model(image)

        text_emb = self.text_proj(text_features)
        image_emb = self.image_proj(image_features)

        # Concatenate modalities, also add mass
        if self.config.USE_MASS == 1:
            fused_emb = torch.cat([text_emb, image_emb, torch.log(mass).unsqueeze(1)], dim=1)
        else:
            fused_emb = torch.cat([text_emb, image_emb], dim=1)

        prediction = self.regressor(fused_emb)

        return prediction.squeeze(-1)


def train(config, train_df, val_df):

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {DEVICE}")

    model = MultimodalModel(config).to(DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(
        config.TEXT_MODEL_NAME
    )


    set_requires_grad(
        model.text_model,
        unfreeze_pattern=config.TEXT_MODEL_UNFREEZE,
        verbose=True
    )

    set_requires_grad(
        model.image_model,
        unfreeze_pattern=config.IMAGE_MODEL_UNFREEZE,
        verbose=True
    )


    optimizer = AdamW([
        {
            "params": [
                p for p in model.text_model.parameters()
                if p.requires_grad
            ],
            "lr": config.TEXT_LR
        },
        {
            "params": [
                p for p in model.image_model.parameters()
                if p.requires_grad
            ],
            "lr": config.IMAGE_LR
        },
        {
            "params": model.text_proj.parameters(),
            "lr": config.HEAD_LR
        },
        {
            "params": model.image_proj.parameters(),
            "lr": config.HEAD_LR
        },
        {
            "params": model.regressor.parameters(),
            "lr": config.HEAD_LR
        }
    ], weight_decay=config.WEIGHT_DECAY)

   

    criterion = nn.L1Loss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )


    transforms = get_transforms(config, ds_type="train")
    val_transforms = get_transforms(config, ds_type="val")

    train_dataset = DishDataset(
        train_df,
        transforms,
        config,
        train=True
    )

    val_dataset = DishDataset(
        val_df,
        val_transforms,
        config,
        train=False
    )

    

    collate = partial(
        collate_fn,
        tokenizer=tokenizer,
        max_length=config.MAX_LEN
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate
    )

    best_val_mae = float("inf")
    patience_counter = 0

    for epoch in range(config.EPOCHS):

        model.train()
    

        total_loss = 0.0
        total_samples = 0

        for batch in train_loader:

            inputs = {
                "input_ids": batch["input_ids"].to(DEVICE),
                "attention_mask": batch["attention_mask"].to(DEVICE),
                "image": batch["image"].to(DEVICE),
                # "mass": batch["mass"].to(DEVICE)
            }

            labels = batch["label"].to(DEVICE)
            mass = batch["mass"].to(DEVICE)
            true_calories = batch["calories"].to(DEVICE)

            if config.USE_MASS:
                inputs["mass"] = mass

            # Forward
            
            optimizer.zero_grad(set_to_none=True)

            predictions = model(**inputs)
            predicted_calories = predictions * mass / 100

            loss = criterion(predicted_calories, true_calories)   # L1 in kcal

            # Backward
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                [
                    p for p in model.parameters()
                    if p.requires_grad
                ],
                max_norm=config.GRAD_CLIP
            )

            optimizer.step()

            # Accumulate loss
            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        avg_train_loss = total_loss / total_samples

        
        val_metrics = validate(
            model,
            config,
            val_loader,
            DEVICE
        )

        val_density_mae = val_metrics["mae_density"]
        val_calories_mae = val_metrics["mae_calories"]
        val_mae = val_calories_mae

        scheduler.step(val_mae)

        print(
            f"Epoch [{epoch + 1}/{config.EPOCHS}] "
            f"| Train MAE (kcal): {avg_train_loss:.2f} "
            f"| Val MAE (kcal): {val_calories_mae:.2f} "
            f"| Val MAE (kcal/100g): {val_density_mae:.3f}"
        )

        
        # Save best model
        if val_mae < best_val_mae:

            best_val_mae = val_mae
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_mae": best_val_mae,
                    "config": {
                        "text_model": config.TEXT_MODEL_NAME,
                        "image_model": config.IMAGE_MODEL_NAME
                    }
                },
                config.SAVE_PATH
            )

            print(
                f"  -> Best model saved! "
                f"Val MAE (total calories): {val_calories_mae:.5f} | "
                f"Val MAE (density): {val_density_mae:.5f}"
            )

        else:
            patience_counter += 1

        
        # Early stopping
        if patience_counter >= config.PATIENCE:
            print("Early stopping triggered.")
            break

    print(f"\nBest validation MAE: {best_val_mae:.5f}")

    checkpoint = torch.load(
        config.SAVE_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    return model




def validate(model, config, val_loader, device):
    model.eval()

    total_density_error = 0.0
    total_calories_error = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in val_loader:

            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "image": batch["image"].to(device),
                # "mass": batch["mass"].to(device)
            }

            labels = batch["label"].to(device)
            mass = batch["mass"].to(device)
            true_calories = batch["calories"].to(device)
            if config.USE_MASS:
                inputs["mass"] = mass

            # Predict kcal/100 g
            predictions = model(**inputs)

            # Calculate total calories
            predicted_calories = predictions * mass / 100

            # Accumulate absolute errors
            total_density_error += (
                torch.abs(predictions - labels).sum().item()
            )

            total_calories_error += (
                torch.abs(predicted_calories - true_calories).sum().item()
            )

            total_samples += labels.size(0)

    return {
        "mae_density": total_density_error / total_samples,
        "mae_calories": total_calories_error / total_samples
    }
