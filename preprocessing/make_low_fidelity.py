import argparse
import os
 
import cv2
import numpy as np
from sklearn.cluster import KMeans

'''
Usage [K=3 <-- determined from elbow.py]
    python preprocessing/make_low_fidelity.py --images_dir processed/images --out_dir processed/lowfi --k 3

Inputs --> processed/images
--> the original images are the high-fidelity images
Outputs --> processed/lowfi
--> the low-fidelity (color quantized) images are saved here
'''

RANDOM_SEED = 42

# to load one image as column vector of grayscale pixel vals
def load_pixels(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return gray, gray.reshape(-1, 1)


# K-means clustering for one image --> assign mode of each cluster as the cluster value
def quantize_mode(gray, pixels, k):
    labels = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10).fit_predict(pixels / 255.0)
 
    quantized = np.zeros(len(pixels), dtype=np.uint8)
    for cluster in range(k):
        cluster_values = pixels[labels == cluster, 0]
        # mode (most frequent) --> used to represent each cluster
        mode_value = np.bincount(cluster_values).argmax()
        quantized[labels == cluster] = mode_value
 
    return quantized.reshape(gray.shape)
 
# run K-means, applying mode color, for all input images --> creating low-fidelity versions
def quantize_all(images_dir, out_dir, k):
    os.makedirs(out_dir, exist_ok=True)
    filenames = sorted(f for f in os.listdir(images_dir) if f.endswith(".png"))
 
    for i, filename in enumerate(filenames):
        gray, pixels = load_pixels(os.path.join(images_dir, filename))
        low = quantize_mode(gray, pixels, k)
        cv2.imwrite(os.path.join(out_dir, filename), low)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(filenames)} done")
 
    print(f"Low-fidelity images: {len(filenames)} written to {out_dir} (K = {k})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--k", type=int, required=True, help="number of clusters (from elbow.py)")
    args = parser.parse_args()
 
    quantize_all(args.images_dir, args.out_dir, args.k)