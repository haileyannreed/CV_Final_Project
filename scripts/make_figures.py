import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")   # save to file (no window needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

'''
Figures for the report

Usage (from the repo root)
    python scripts/make_figures.py --out_dir figures
    --> bar chart & training curves only need results/ (in the repo)
    --> example predictions & low-fidelity figure also need processed/ and runs/ (on the training server)

Outputs --> figures/dice_by_dataset.png, training_curves.png, examples.png, lowfi.png
'''

# U-Net = blue, DeltaSegment = orange (colorblind-safe pair)
COLORS = {"unet": "#257de0", "deltasegment": "#f47230"}
NAMES = {"unet": "U-Net", "deltasegment": "DeltaSegment"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
DATASETS = [("ALL", "All (954)"), ("BUSI", "BUSI (647)"), ("BUS_UDIAT", "UDIAT (163)"), ("RODTOOK", "RODTOOK (144)")]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
})


def mean_dice(summary_csv, dataset):
    summary = pd.read_csv(summary_csv)
    return summary.loc[summary["dataset"] == dataset, "dice_mean"].item()


# grouped bars --> Dice per dataset, one panel per loss
def dice_by_dataset(results_dir, out_dir):
    panels = [("Dice loss", {"unet": "unet", "deltasegment": "deltasegment"}),
              ("Focal loss", {"unet": "focal/unet", "deltasegment": "focal/deltasegment_rerun"})]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    x = np.arange(len(DATASETS))
    width = 0.38
    for ax, (title, folders) in zip(axes, panels):
        for i, model in enumerate(["unet", "deltasegment"]):
            csv = os.path.join(results_dir, folders[model], "summary_all_folds.csv")
            values = [mean_dice(csv, d) for d, _ in DATASETS]
            offset = (i - 0.5) * (width + 0.02)     # small gap between the two bars
            bars = ax.bar(x + offset, values, width, color=COLORS[model], label=NAMES[model])
            for bar, v in zip(bars, values):        # value labels on every bar
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
        ax.set_xticks(x, [label for _, label in DATASETS])
        ax.set_ylim(0, 0.85)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean test Dice (5 folds)")
    axes[0].legend(frameon=False, loc="upper left", ncols=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dice_by_dataset.png"))
    plt.close(fig)


# validation Dice per epoch --> one panel per fold, both models (Dice loss runs)
def training_curves(results_dir, out_dir):
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8), sharey=True)
    for k, ax in enumerate(axes, start=1):
        for model in ["unet", "deltasegment"]:
            history = pd.read_csv(os.path.join(results_dir, model, f"fold{k}", "history.csv"))
            ax.plot(history["epoch"], history["val_dice"], color=COLORS[model], lw=2, label=NAMES[model])
        ax.set_title(f"Fold {k}", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("Epoch")
        ax.yaxis.grid(True, color=GRID)
        ax.set_ylim(0, 0.85)
    axes[0].set_ylabel("Validation Dice")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curves.png"))
    plt.close(fig)


def load_gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def load_pred(runs_dir, model, image_id):
    for fold in range(1, 6):
        path = os.path.join(runs_dir, model, "predictions", f"fold{fold}", f"{image_id}.npy")
        if os.path.exists(path):
            return np.load(path) >= 0.5
    raise FileNotFoundError(image_id)


# scan with a filled mask (color) and the ground-truth outline (white, dashed look via thin line)
def overlay(ax, image, mask, color=None, gt=None):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    if mask is not None and mask.any():
        rgba = np.zeros((*mask.shape, 4))
        rgba[mask] = matplotlib.colors.to_rgba(color, 0.45)
        ax.imshow(rgba)
        ax.contour(mask, levels=[0.5], colors=[color], linewidths=1.5)
    if gt is not None:
        ax.contour(gt, levels=[0.5], colors=["white"], linewidths=1, linestyles="--")
    ax.set_xticks([])
    ax.set_yticks([])


# pick example cases from the Dice loss runs --> typical case per dataset, a case DeltaSegment wins, a hard case
def pick_examples(results_dir):
    unet = pd.read_csv(os.path.join(results_dir, "unet", "per_image_all_folds.csv"), dtype={"id": str}).set_index("id")
    ds = pd.read_csv(os.path.join(results_dir, "deltasegment", "per_image_all_folds.csv"), dtype={"id": str}).set_index("id")
    both = unet[["dataset", "dice"]].join(ds["dice"], rsuffix="_ds")
    picks = []
    for dataset, label in DATASETS[1:]:
        g = both[both["dataset"] == dataset]
        typical = (g["dice"] - g["dice"].median()).abs() + (g["dice_ds"] - g["dice_ds"].median()).abs()
        picks.append((typical.idxmin(), f"Typical {label.split()[0]} case"))
    picks.append(((both["dice_ds"] - both["dice"]).idxmax(), "DeltaSegment better"))
    hard = both[(both["dice"] < 0.3) & (both["dice_ds"] < 0.3)]
    if len(hard):
        picks.append((hard.index[len(hard) // 2], "Hard case (both miss)"))
    return picks, both


def examples(results_dir, runs_dir, data_dir, out_dir):
    picks, scores = pick_examples(results_dir)
    fig, axes = plt.subplots(len(picks), 4, figsize=(9, 2.35 * len(picks)))
    for row, (image_id, label) in zip(axes, picks):
        image = load_gray(os.path.join(data_dir, "images", f"{image_id}.png"))
        gt = load_gray(os.path.join(data_dir, "masks", f"{image_id}.png")) > 0
        overlay(row[0], image, None)
        overlay(row[1], image, gt, "#00b894")
        overlay(row[2], image, load_pred(runs_dir, "unet", image_id), COLORS["unet"], gt)
        overlay(row[3], image, load_pred(runs_dir, "deltasegment", image_id), COLORS["deltasegment"], gt)
        row[0].set_ylabel(f"{label}\n{image_id}", color=TEXT, fontsize=9)
        row[2].set_title(f"Dice {scores.loc[image_id, 'dice']:.2f}", color=TEXT, fontsize=9)
        row[3].set_title(f"Dice {scores.loc[image_id, 'dice_ds']:.2f}", color=TEXT, fontsize=9)
    for ax, title in zip(axes[0], ["Ultrasound", "Ground truth", "U-Net", "DeltaSegment"]):
        ax.set_title(title + ("\n" + ax.get_title() if ax.get_title() else ""), color=TEXT, fontsize=10)
    fig.text(0.5, 0.005, "White dashed line = ground-truth outline", ha="center", color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.01, 1, 1))
    fig.savefig(os.path.join(out_dir, "examples.png"))
    plt.close(fig)


# what DeltaSegment sees --> high-fidelity scan, low-fidelity (k=3) copy, and their normalized difference
def lowfi(results_dir, data_dir, out_dir):
    picks, _ = pick_examples(results_dir)
    picks = picks[:3]   # one typical case per dataset
    fig, axes = plt.subplots(len(picks), 3, figsize=(7, 2.35 * len(picks)))
    for row, (image_id, label) in zip(axes, picks):
        high = load_gray(os.path.join(data_dir, "images", f"{image_id}.png")).astype(np.float32)
        low = load_gray(os.path.join(data_dir, "lowfi", f"{image_id}.png")).astype(np.float32)
        diff = np.abs(high - low)
        diff = (diff - diff.min()) / max(diff.max() - diff.min(), 1e-6)
        for ax, img in zip(row, [high, low, diff * 255]):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(label.replace("Typical ", "").replace(" case", ""), color=TEXT, fontsize=9)
    for ax, title in zip(axes[0], ["High-fidelity (original)", "Low-fidelity (k = 3)", "Normalized difference"]):
        ax.set_title(title, color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lowfi.png"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--data_dir", default="processed")
    parser.add_argument("--out_dir", default="figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dice_by_dataset(args.results_dir, args.out_dir)
    training_curves(args.results_dir, args.out_dir)
    if os.path.isdir(args.data_dir) and os.path.isdir(args.runs_dir):
        examples(args.results_dir, args.runs_dir, args.data_dir, args.out_dir)
        lowfi(args.results_dir, args.data_dir, args.out_dir)
    else:
        print(f"skipping image figures ({args.data_dir} or {args.runs_dir} not found)")
    print("figures saved to", args.out_dir)
