import argparse
import os

import cv2
import numpy as np
from sklearn.cluster import KMeans

'''
Pseudo-color experiment: does DeltaSegment do better when the ultrasound images are in color?
Ultrasound has no real color (R = G = B), so color is added artificially with a colormap
(each gray level --> one RGB color). No new information is added; only the representation changes.

Outputs (in out_dir)
    images/  --> colored version of processed/images (high-fidelity input)
    lowfi/   --> K-means on RGB pixel values (3-D, like the original DeltaSegment), each cluster
                 replaced by its most frequent color (mode), K = 3
    masks    --> link to the grayscale experiment's masks (unchanged)

Usage
    python scripts/make_pseudocolor.py --src processed --out_dir processed_rgb --k 3
'''

RANDOM_SEED = 42


def quantize_rgb_mode(image, k):
    pixels = image.reshape(-1, 3)
    labels = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10).fit_predict(pixels / 255.0)
    out = np.zeros_like(pixels)
    for cluster in range(k):
        colors, counts = np.unique(pixels[labels == cluster], axis=0, return_counts=True)
        out[labels == cluster] = colors[counts.argmax()]      # mode color of the cluster
    return out.reshape(image.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="processed")
    parser.add_argument("--out_dir", default="processed_rgb")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--colormap", default="JET", help="OpenCV colormap name, e.g. JET, VIRIDIS")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cmap = getattr(cv2, "COLORMAP_" + args.colormap.upper())
    for sub in ("images", "lowfi"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    masks_link = os.path.join(args.out_dir, "masks")
    if not os.path.exists(masks_link):
        os.symlink(os.path.abspath(os.path.join(args.src, "masks")), masks_link)

    names = sorted(f for f in os.listdir(os.path.join(args.src, "images")) if f.endswith(".png"))
    if args.limit:
        names = names[:args.limit]
    for i, name in enumerate(names):
        gray = cv2.imread(os.path.join(args.src, "images", name), cv2.IMREAD_GRAYSCALE)
        color = cv2.applyColorMap(gray, cmap)
        cv2.imwrite(os.path.join(args.out_dir, "images", name), color)
        cv2.imwrite(os.path.join(args.out_dir, "lowfi", name), quantize_rgb_mode(color, args.k))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(names)} done", flush=True)
    print(f"{len(names)} images written to {args.out_dir} (colormap {args.colormap}, K = {args.k})")
