import argparse
import logging
import os
from collections import defaultdict
from datetime import datetime

import albumentations as A
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

from dataset import KeypointDataset, KeypointUniformSampler
from model_factory import MultiTaskModelFactory
from utils import evaluate_keypoint, keypoint_collate_fn, set_seed


LEARNING_RATE = 1e-4
BATCH_SIZE = 4
NUM_EPOCHS =35
DATA_ROOT_PATH = "data"
ENCODER = "vit_small_patch14_dinov2.lvd142m"
ENCODER_WEIGHTS = "pretrained"
RANDOM_SEED = 42
MODEL_SAVE_PATH = "best_model.pth"
LOG_SAVE_PATH = os.path.join("log", f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
VAL_SPLIT = 0.2
HEATMAP_SIZE = (64, 64)
HEATMAP_SIGMA = 1.8
INPUT_SIZE = 518
EXTRA_REGRESSION_TASK_IDS = {"A4C", "AOP", "FA", "HC", "IVC", "PLAX", "PSAX"}
USE_FPN = True  # ← 开关：设为 True 启用 FPN 特征金字塔


def _build_task_configs(dataframe):
    configs = []
    seen = set()
    for _, row in dataframe.iterrows():
        task_name = str(row["task_name"])
        task_id = str(row["task_id"])
        if task_name != "Regression" and task_id not in EXTRA_REGRESSION_TASK_IDS:
            continue
        if task_id in seen:
            continue
        seen.add(task_id)
        configs.append(
            {
                "task_id": task_id,
                "task_name": "Regression",
                "num_classes": int(row["num_classes"]),
            }
        )
    if not configs:
        raise ValueError("No keypoint tasks found in dataset.")
    return configs


def _stratified_split_indices(dataframe, val_split: float, seed: int):
    if not (0.0 < float(val_split) < 1.0):
        raise ValueError("val_split must be in (0, 1).")

    rng = np.random.RandomState(seed)
    train_indices = []
    val_indices = []

    for _, group in dataframe.groupby("task_id", sort=True):
        indices = np.array(group.index.to_numpy(), copy=True)
        rng.shuffle(indices)

        total = len(indices)
        # Per-task split count (rounded) to keep each task close to the requested ratio.
        val_count = int(round(total * float(val_split)))
        if total >= 2:
            val_count = max(1, min(total - 1, val_count))
        else:
            val_count = 0

        val_indices.extend(indices[:val_count].tolist())
        train_indices.extend(indices[val_count:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def setup_logger(log_path: str) -> logging.Logger:
    """Setup logger with file and console handlers."""
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)

    # File handler
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(file_format)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_format)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def main(val_split: float = VAL_SPLIT, use_fpn: bool = USE_FPN):
    metric_column = "MRE↓"
    metric_label = "MRE↓"

    # Create log directory if it doesn't exist
    os.makedirs("log", exist_ok=True)

    # Setup logger
    logger = setup_logger(LOG_SAVE_PATH)
    logger.info(f"Training log saved to: {LOG_SAVE_PATH}")

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device used: {device}")

    logger.info(f"FPN neck: {'ENABLED' if use_fpn else 'DISABLED'} (set USE_FPN={use_fpn} at top of train.py)")

    train_transforms = A.Compose(
        [
            A.Resize(INPUT_SIZE, INPUT_SIZE),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussNoise(p=0.1),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    val_transforms = A.Compose(
        [
            A.Resize(INPUT_SIZE, INPUT_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    temp_dataset = KeypointDataset(
        data_root=DATA_ROOT_PATH,
        transforms=train_transforms,
        heatmap_size=HEATMAP_SIZE,
        sigma=HEATMAP_SIGMA,
        use_heatmaps=True,
    )

    task_configs = _build_task_configs(temp_dataset.dataframe)
    task_id_to_name = {cfg["task_id"]: cfg["task_name"] for cfg in task_configs}

    train_indices, val_indices = _stratified_split_indices(
        temp_dataset.dataframe,
        val_split=val_split,
        seed=RANDOM_SEED,
    )
    train_size = len(train_indices)
    val_size = len(val_indices)

    train_dataset = KeypointDataset(
        data_root=DATA_ROOT_PATH,
        transforms=train_transforms,
        heatmap_size=HEATMAP_SIZE,
        sigma=HEATMAP_SIGMA,
        use_heatmaps=True,
    )
    train_dataset.dataframe = temp_dataset.dataframe.reset_index(drop=True)

    val_dataset = KeypointDataset(
        data_root=DATA_ROOT_PATH,
        transforms=val_transforms,
        heatmap_size=HEATMAP_SIZE,
        sigma=HEATMAP_SIGMA,
        use_heatmaps=True,
    )
    val_dataset.dataframe = temp_dataset.dataframe.reset_index(drop=True)

    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    val_subset = torch.utils.data.Subset(val_dataset, val_indices)

    logger.info(
        f"Dataset split (per-task stratified, val_split={val_split:.3f}): "
        f"{train_size} training samples, {val_size} validation samples"
    )

    train_subset.dataframe = train_dataset.dataframe.iloc[train_indices].reset_index(drop=True)

    train_sampler = KeypointUniformSampler(train_subset, batch_size=BATCH_SIZE)
    train_loader = torch.utils.data.DataLoader(
        train_subset,
        batch_sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=keypoint_collate_fn,
    )

    val_loader = torch.utils.data.DataLoader(
        val_subset,
        batch_size=8,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=keypoint_collate_fn,
    )

    model = MultiTaskModelFactory(
        encoder_name=ENCODER,
        encoder_weights=ENCODER_WEIGHTS,
        task_configs=task_configs,
        heatmap_size=HEATMAP_SIZE,
        use_fpn=use_fpn,
    ).to(device)

    param_groups = [{"params": model.encoder.parameters(), "lr": LEARNING_RATE * 0.2}]
    for task_id, head in model.heads.items():
        param_groups.append({"params": head.parameters(), "lr": LEARNING_RATE * 10.0})
        logger.info(f"Task head {task_id} LR: {LEARNING_RATE * 10.0}")

    optimizer = optim.AdamW(param_groups)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    best_val_score = float("inf")
    logger.info(f"Best-checkpoint metric: {metric_label} (lower is better)")
    logger.info("=" * 50)
    logger.info("--- Start Keypoint Training ---")

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_train_losses = defaultdict(list)
        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Train]")

        for batch in loop:
            images = batch["image"].to(device)
            task_ids = batch["task_id"]
            batch_loss_values = []

            # Handle mixed-task batches safely (different tasks can have different keypoint counts).
            for current_task_id in sorted(set(task_ids)):
                task_indices = [i for i, tid in enumerate(task_ids) if tid == current_task_id]
                task_images = images[task_indices]
                task_heatmaps = torch.stack([batch["heatmap"][i] for i in task_indices], 0).to(device)

                # Forward pass (FPN applied inside model if enabled)
                pred_logits, pred_heatmaps = model(task_images, task_id=current_task_id, return_prior=True)
                loss = F.mse_loss(pred_heatmaps, task_heatmaps)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                loss_value = float(loss.item())
                batch_loss_values.append(loss_value)
                epoch_train_losses[current_task_id].append(loss_value)

            mean_batch_loss = float(np.mean(batch_loss_values)) if batch_loss_values else 0.0
            loop.set_postfix(loss=mean_batch_loss, groups=len(set(task_ids)), lr=scheduler.get_last_lr()[0])

        logger.info(f"\n--- Epoch {epoch + 1} Average Train Loss ---")
        for task_id in sorted(epoch_train_losses.keys()):
            avg_loss = float(np.mean(epoch_train_losses[task_id]))
            logger.info(f"  - {task_id}: {avg_loss:.4f}")

        val_results_df = evaluate_keypoint(model, val_loader, device, task_id_to_name)
        selected_val_score = float("inf")
        if not val_results_df.empty and metric_column in val_results_df.columns:
            selected_val_score = float(val_results_df[metric_column].mean())

        logger.info(f"\n--- Epoch {epoch + 1} Validation Report ---")
        if not val_results_df.empty:
            # Format numeric columns to 4 decimal places
            format_dict = {col: "{:.4f}" for col in val_results_df.columns if col != "Task ID"}
            logger.info(val_results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        logger.info(f"--- Average Val {metric_label} (Lower is better): {selected_val_score:.4f} ---")

        if selected_val_score < best_val_score:
            best_val_score = selected_val_score
            state_dict = model.state_dict()
            torch.save(state_dict, MODEL_SAVE_PATH)
            logger.info(f"-> New best model saved! {metric_label} improved to: {best_val_score:.4f}")

        scheduler.step()

    logger.info(f"\n--- Training Finished ---")
    logger.info(f"Best model saved at: {MODEL_SAVE_PATH}")
    logger.info(f"Training log saved at: {LOG_SAVE_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Keypoint training script")
    parser.add_argument(
        "--val-split",
        type=float,
        default=VAL_SPLIT,
        help="Validation ratio per task (0~1), e.g. 0.2 means each task uses 20% for validation.",
    )
    parser.add_argument(
        "--fpn",
        action="store_true",
        default=USE_FPN,
        help=f"Enable FPN neck (default: {USE_FPN}).",
    )
    parser.add_argument(
        "--no-fpn",
        action="store_true",
        help="Force disable FPN neck, overriding default.",
    )
    args = parser.parse_args()

    # --no-fpn takes precedence over --fpn
    use_fpn = USE_FPN
    if args.no_fpn:
        use_fpn = False
    elif args.fpn:
        use_fpn = True

    main(val_split=float(args.val_split), use_fpn=use_fpn)
