import argparse
import os
import random
 
import cv2
import matplotlib
matplotlib.use("Agg")   # save plots to file (no window needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

RANDOM_SEED = 42
K_VALUES = range(1,10)

# each image --> transform to column vector of grayscale values
def load_pixels(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return gray, gray.reshape(-1, 1)

# find the elbow --> K whose point is farthest from the line connecting the endpoints of distortion curve
def find_elbow(ks, distortions):
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(distortions) - distortions[-1]) / (distortions[0] - distortions[-1])
    distance_from_line = np.abs(x + y - 1) / np.sqrt(2)
    return ks[int(np.argmax(distance_from_line))]

# elbow method --> for each image, run K-means for every K, avg distortion per K
def elbow(sheet, images_dir, samples_per_dataset, out_dir):
    random.seed(RANDOM_SEED)
    ks = list(K_VALUES)
    curves = {}     # dataset name -> list of per-image distortion curves
 
    for dataset in sheet["Origin_dataset"].unique():
        names = [str(n) for n in sheet[sheet["Origin_dataset"] == dataset]["Name"]]
        names = [n for n in names if os.path.exists(os.path.join(images_dir, n + ".png"))]
        if len(names) == 0:
            continue    # dataset not built yet
 
        sample = random.sample(names, min(samples_per_dataset, len(names)))
        print(f"{dataset}: running elbow on {len(sample)} images...")
 
        curves[dataset] = []
        for name in sample:
            _, pixels = load_pixels(os.path.join(images_dir, name + ".png"))
            pixels = pixels / 255.0
            curve = [KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10).fit(pixels).inertia_ for k in ks]
            curves[dataset].append(curve)
 
    # average curve: all datasets combined & each dataset on its own
    results = {"ALL": np.mean([c for d in curves for c in curves[d]], axis=0)}
    for dataset in curves:
        results[dataset] = np.mean(curves[dataset], axis=0)
 
    # plot -- each curve divided by its K=1 value so datasets are comparable on one plot
    plt.figure(figsize=(7, 5))
    print("\nElbow Results")
    for label, curve in results.items():
        k_best = find_elbow(ks, curve)
        print(f"{label:10s} suggested K = {k_best}")
        style = "k-o" if label == "ALL" else "--o"
        plt.plot(ks, curve / curve[0], style, label=f"{label} (elbow K={k_best})")
    plt.xlabel("K (number of clusters)")
    plt.ylabel("Mean distortion (relative to K=1)")
    plt.title("Elbow method: K-means on pixel intensities")
    plt.xticks(ks)
    plt.legend()
    plt.grid(alpha=0.3)
 
    os.makedirs(out_dir, exist_ok=True)
    plot_path = os.path.join(out_dir, "elbow.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"\nElbow plot saved to {plot_path}")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--out_dir", required=True, help="where elbow.png is saved")
    parser.add_argument("--sheet", default="splits/ALL_IMAGES.xlsx")
    parser.add_argument("--samples", type=int, default=50, help="images sampled per dataset")
    args = parser.parse_args()
 
    sheet = pd.read_excel(args.sheet)
    elbow(sheet, args.images_dir, args.samples, args.out_dir)