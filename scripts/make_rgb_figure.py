import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

'''
Pseudo-color experiment figure: the same scan in grayscale & pseudo-color, each with its K = 3 low-fidelity copy
Usage (on the training server): python scripts/make_rgb_figure.py --image_id "malignant (102)"
'''

parser = argparse.ArgumentParser()
parser.add_argument("--image_id", default="malignant (102)")
parser.add_argument("--gray_dir", default="processed")
parser.add_argument("--rgb_dir", default="processed_rgb")
parser.add_argument("--out", default="figures/gray_vs_rgb.png")
args = parser.parse_args()

load = lambda d, sub: cv2.cvtColor(cv2.imread(os.path.join(d, sub, args.image_id + ".png")), cv2.COLOR_BGR2RGB)
rows = [("Grayscale (original)", args.gray_dir), ("Pseudo-color (JET colormap)", args.rgb_dir)]
fig, axes = plt.subplots(2, 2, figsize=(6, 6.2))
for row, (label, d) in zip(axes, rows):
    for ax, sub in zip(row, ["images", "lowfi"]):
        ax.imshow(load(d, sub))
        ax.set_xticks([]); ax.set_yticks([])
    row[0].set_ylabel(label, fontsize=10)
for ax, title in zip(axes[0], ["High-fidelity input", "Low-fidelity input (K = 3)"]):
    ax.set_title(title, fontsize=10)
fig.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
fig.savefig(args.out, dpi=300)
print("saved", args.out)
