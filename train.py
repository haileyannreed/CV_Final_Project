import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import NUM_FOLDS, make_loaders
from evaluate import evaluate, summarize
from models.deltasegment import Semi_siamese_
from models.unet import UNet

'''
Training (BUS-Set training procedure, rewritten in PyTorch from their Keras scripts/unet-inference.py)

BUS-Set settings --> batch 16, max 50 epochs, Adam lr 0.001, Dice loss
                 --> early stopping: stop after 10 epochs without val loss improving
                 --> reduce lr x0.1 after 5 epochs without val loss improving
                 --> keep the weights with the best val loss, then predict the test fold
Models --> unet:         input = high-fidelity image
       --> deltasegment: inputs = high-fidelity image & low-fidelity image (processed/lowfi)
       --> both output 2 channels (background, lesion) --> softmax --> lesion probability

Usage
    python train.py --model unet --fold 1
    python train.py --model deltasegment --fold all
    python train.py --model unet --fold 1 --epochs 1 --limit 32      # quick test run

Outputs (in --out_dir, default runs/)
    runs/<model>/fold<k>/best.pt               --> best weights
    runs/<model>/fold<k>/history.csv           --> loss & dice per epoch
    runs/<model>/predictions/fold<k>/<ID>.npy  --> lesion probability (224x224) for each test image
    runs/<model>/fold<k>/summary.csv           --> evaluate.py results for this fold
Evaluate all folds together afterwards
    python evaluate.py --pred_dir runs/<model>/predictions --out_dir runs/<model>/results
'''


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(name, deltaseg_out_channels):
    if name == "unet":
        return UNet(in_channels=3, out_channels=2)
    # DeltaSegment --> decoder outputs are subtracted then passed to conv_layer, which expects 3 channels
    # TODO confirm with Hailey: out_channels=3 (the default of 1 does not match conv_layer)
    return Semi_siamese_(in_channels=3, out_channels=deltaseg_out_channels)


# run the model on one batch --> 2-channel logits (N, 2, H, W)
def forward(model, batch, model_name, device):
    image = batch["image"].to(device)
    if model_name == "deltasegment":
        return model(image, batch["lowfi"].to(device))   # (high-fidelity, low-fidelity)
    return model(image)


# BUS-Set Dice loss --> 1 - dice, smooth=1, computed over the whole batch (like Keras K.flatten)
def dice_loss(logits, mask, smooth=1.0):
    prob = F.softmax(logits, dim=1)[:, 1]
    intersection = (prob * mask).sum()
    return 1 - (2 * intersection + smooth) / (prob.sum() + mask.sum() + smooth)


# focal loss (used in the DeltaSegment paper) --> cross-entropy that downweights easy pixels
def focal_loss(logits, mask, gamma=2.0):
    log_p = F.log_softmax(logits, dim=1).gather(1, mask.long().unsqueeze(1)).squeeze(1)
    return (-(1 - log_p.exp()) ** gamma * log_p).mean()


def compute_loss(logits, mask, loss_name):
    if loss_name == "dice":
        return dice_loss(logits, mask)
    if loss_name == "focal":
        return focal_loss(logits, mask)
    ce = F.cross_entropy(logits, mask.long())
    if loss_name == "ce":
        return ce
    return dice_loss(logits, mask) + ce     # "dice_ce"


# one pass over a loader --> mean loss & mean dice (thresholded at 0.5)
def run_epoch(model, loader, args, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_dice, n = 0.0, 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            mask = batch["mask"].to(device)
            logits = forward(model, batch, args.model, device)
            loss = compute_loss(logits, mask, args.loss)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            pred = logits.argmax(dim=1).float()
            inter = (pred * mask).sum(dim=(1, 2))
            dice = 2 * inter / (pred.sum(dim=(1, 2)) + mask.sum(dim=(1, 2))).clamp(min=1)
            total_loss += loss.item() * len(mask)
            total_dice += dice.sum().item()
            n += len(mask)
    return total_loss / n, total_dice / n


# predict the test fold with the best weights --> save lesion probability per image
def predict(model, loader, args, device, pred_dir):
    os.makedirs(pred_dir, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            prob = F.softmax(forward(model, batch, args.model, device), dim=1)[:, 1].cpu().numpy()
            for name, p in zip(batch["id"], prob):
                np.save(os.path.join(pred_dir, f"{name}.npy"), p.astype(np.float32))


# --limit N --> keep only the first N images of each split (quick test runs)
def limit_loader(loader, n):
    if n:
        dataset = loader.dataset
        dataset.ids = dataset.ids[:n]
    return loader


def train_fold(fold, args, device):
    set_seed(args.seed)
    fold_dir = os.path.join(args.out_dir, args.model, f"fold{fold}")
    pred_dir = os.path.join(args.out_dir, args.model, "predictions", f"fold{fold}")
    os.makedirs(fold_dir, exist_ok=True)
    weights_path = os.path.join(fold_dir, "best.pt")

    train_loader, val_loader, test_loader = [
        limit_loader(loader, args.limit) for loader in make_loaders(
            fold, args.data_dir, args.splits_dir, use_lowfi=args.model == "deltasegment",
            lowfi_name=args.lowfi_name, batch_size=args.batch_size, num_workers=args.num_workers)]
    print(f"\n=== {args.model} fold {fold}: train {len(train_loader.dataset)} (with flips), "
          f"val {len(val_loader.dataset)}, test {len(test_loader.dataset)} ===")

    model = build_model(args.model, args.deltaseg_out_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Keras ReduceLROnPlateau defaults --> min_delta 1e-4 (absolute)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=args.lr_patience, threshold=1e-4, threshold_mode="abs")

    history, best_val, epochs_without_improvement = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_dice = run_epoch(model, train_loader, args, device, optimizer)
        val_loss, val_dice = run_epoch(model, val_loader, args, device)
        scheduler.step(val_loss)

        improved = val_loss < best_val
        if improved:
            best_val, epochs_without_improvement = val_loss, 0
            torch.save(model.state_dict(), weights_path)
        else:
            epochs_without_improvement += 1

        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": train_loss, "train_dice": train_dice,
                        "val_loss": val_loss, "val_dice": val_dice, "lr": lr})
        pd.DataFrame(history).round(5).to_csv(os.path.join(fold_dir, "history.csv"), index=False)
        print(f"epoch {epoch:3d} | train loss {train_loss:.4f} dice {train_dice:.4f} | "
              f"val loss {val_loss:.4f} dice {val_dice:.4f} | lr {lr:.0e} | {time.time() - start:.0f}s"
              + (" | saved best" if improved else ""))

        if epochs_without_improvement >= args.patience:
            print(f"early stopping: no val loss improvement for {args.patience} epochs")
            break

    # best weights --> predict test fold --> evaluate
    model.load_state_dict(torch.load(weights_path, map_location=device))
    predict(model, test_loader, args, device, pred_dir)
    summary = summarize(evaluate(pred_dir, os.path.join(args.data_dir, "masks"),
                                 os.path.join(args.splits_dir, "ALL_IMAGES.xlsx")))
    summary.to_csv(os.path.join(fold_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["unet", "deltasegment"])
    parser.add_argument("--fold", default="all", help="1-5 or 'all'")
    parser.add_argument("--data_dir", default="processed")
    parser.add_argument("--splits_dir", default="splits")
    parser.add_argument("--lowfi_name", default="lowfi", help="low-fidelity folder inside data_dir")
    parser.add_argument("--out_dir", default="runs")
    # BUS-Set settings
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=10, help="early stopping patience")
    parser.add_argument("--lr_patience", type=int, default=5, help="epochs before lr x0.1")
    parser.add_argument("--seed", type=int, default=1)
    # open questions --> easy to change
    parser.add_argument("--loss", default="dice", choices=["dice", "focal", "ce", "dice_ce"],
                        help="BUS-Set used dice; the DeltaSegment paper used focal (same loss for all its models)")
    parser.add_argument("--deltaseg_out_channels", type=int, default=3)
    # running
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="use only N images per split (quick test)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    folds = range(1, NUM_FOLDS + 1) if args.fold == "all" else [int(args.fold)]
    for fold in folds:
        train_fold(fold, args, device)
