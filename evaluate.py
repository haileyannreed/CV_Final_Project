import argparse
import os

import cv2
import numpy as np
import pandas as pd

'''
Evaluation (follows the BUS-Set analysis scripts: analysis_files/AN_DATASET.py)

Inputs --> pred_dir: one predicted mask per test image, named by image ID
           --> <ID>.npy (lesion probability 0-1, 224x224) or <ID>.png (0/255 mask)
           --> subfolders are searched too, so one folder holding all 5 folds works
       --> processed/masks: ground truth masks
       --> splits/ALL_IMAGES.xlsx: which dataset each image came from
Metrics per image (same definitions as BUS-Set):
    dice     --> 2|pred & gt| / (|pred| + |gt|)
    iou_lesion --> |pred & gt| / |pred | gt|  (the IoU reported in the BUS-Set paper tables)
    iou      --> mean of lesion IoU & background IoU (BUS-Set analysis script)
    accuracy --> fraction of pixels labeled correctly
    detected --> 1 if the prediction is not empty and its center falls inside the ground truth lesion's box
Output --> <out_dir>/per_image.csv and <out_dir>/summary.csv (one row per dataset + ALL)

Usage
    python evaluate.py --pred_dir predictions/unet --out_dir results/unet

train.py should save each test prediction as the lesion probability:
    np.save(os.path.join(pred_dir, f"{image_id}.npy"), prob)   # prob = softmax(output)[1], shape (224, 224)
'''

THRESHOLD = 0.5     # probability --> binary mask (BUS-Set saved raw probabilities; threshold not stated in paper)


# load a prediction as a binary mask (224x224)
def load_prediction(path, threshold=THRESHOLD):
    if path.endswith(".npy"):
        return np.squeeze(np.load(path)) >= threshold
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 0


def dice(gt, pred):
    total = gt.sum() + pred.sum()
    return 2.0 * (gt & pred).sum() / total if total > 0 else 1.0     # both empty --> perfect


def iou_lesion(gt, pred):
    union = (gt | pred).sum()
    return (gt & pred).sum() / union if union > 0 else 1.0


# IoU averaged over the 2 classes (lesion, background) & pixel accuracy
def iou_and_accuracy(gt, pred):
    ious = []
    for cls in (True, False):
        g, p = gt == cls, pred == cls
        union = (g | p).sum()
        ious.append((g & p).sum() / union if union > 0 else 1.0)
    return float(np.mean(ious)), float((gt == pred).mean())


# detection --> prediction is not empty & its center of mass is inside the bounding box of the ground truth
def detected(gt, pred):
    if pred.sum() == 0 or gt.sum() == 0:
        return 0
    ys, xs = np.nonzero(gt)
    py, px = np.argwhere(pred).mean(axis=0).round()
    return int(xs.min() <= px <= xs.max() and ys.min() <= py <= ys.max())


# score one image
def score(gt, pred):
    iou, acc = iou_and_accuracy(gt, pred)
    return {"dice": dice(gt, pred), "iou_lesion": iou_lesion(gt, pred), "iou": iou, "accuracy": acc,
            "detected": detected(gt, pred)}


# find every prediction file under pred_dir --> {image ID: path}
def find_predictions(pred_dir):
    preds = {}
    for root, _, files in os.walk(pred_dir):
        for f in files:
            name, ext = os.path.splitext(f)
            if ext in (".npy", ".png"):
                if name in preds:
                    raise ValueError(f"two predictions for image {name}: {preds[name]} and {os.path.join(root, f)}")
                preds[name] = os.path.join(root, f)
    return preds


# summary stats per dataset --> same columns as the BUS-Set tables
def summarize(per_image):
    rows = []
    groups = [("ALL", per_image)] + list(per_image.groupby("dataset"))
    for name, g in groups:
        rows.append({
            "dataset": name,
            "n": len(g),
            "dice_mean": g["dice"].mean(),
            "dice_median": g["dice"].median(),
            "dice_std": g["dice"].std(),
            "dice_mean_above_0.5": g.loc[g["dice"] > 0.5, "dice"].mean(),   # BUS-Set "mid dice"
            "iou_lesion_mean": g["iou_lesion"].mean(),
            "iou_lesion_median": g["iou_lesion"].median(),
            "iou_mean": g["iou"].mean(),
            "iou_median": g["iou"].median(),
            "accuracy_mean": g["accuracy"].mean(),
            "detection_rate": g["detected"].mean(),     # BUS-Set "TPR"
        })
    return pd.DataFrame(rows).round(4)


def evaluate(pred_dir, masks_dir, sheet_path, threshold=THRESHOLD):
    sheet = pd.read_excel(sheet_path)
    dataset_of = dict(zip(sheet["Name"].astype(str), sheet["Origin_dataset"]))

    rows = []
    for name, path in sorted(find_predictions(pred_dir).items()):
        gt_path = os.path.join(masks_dir, name + ".png")
        if not os.path.exists(gt_path):
            print("Missing ground truth:", name)
            continue
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE) > 0
        pred = load_prediction(path, threshold)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred.astype(np.uint8), gt.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        rows.append({"id": name, "dataset": dataset_of.get(name, "unknown"), **score(gt, pred)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--masks_dir", default="processed/masks")
    parser.add_argument("--sheet", default="splits/ALL_IMAGES.xlsx")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    per_image = evaluate(args.pred_dir, args.masks_dir, args.sheet, args.threshold)
    if per_image.empty:
        raise SystemExit(f"No predictions found in {args.pred_dir}")
    summary = summarize(per_image)

    os.makedirs(args.out_dir, exist_ok=True)
    per_image.round(4).to_csv(os.path.join(args.out_dir, "per_image.csv"), index=False)
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False))
