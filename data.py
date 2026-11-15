import os

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.utils import shuffle
from torch.utils.data import DataLoader, Dataset

'''
Data loading for training & evaluation (follows the BUS-Set data loader, rewritten in PyTorch)

Inputs --> processed/images, processed/masks, processed/lowfi (from preprocessing/)
       --> splits/FOLD_1..5.xlsx
Folds (same as BUS-Set) --> test = FOLD_k, the other 4 folds are shuffled (random_state=0) and split 80/20 into train/val
Each item is a dict:
    'id'    --> image name, ex) '100149' or 'benign (191)'
    'image' --> float tensor (3, 224, 224), values 0-1  [high-fidelity]
    'lowfi' --> float tensor (3, 224, 224), values 0-1  [low-fidelity, only if lowfi_dir is given --> DeltaSegment]
    'mask'  --> float tensor (224, 224), values 0 (background) or 1 (lesion)

Usage (in train.py)
    from data import make_loaders
    train_loader, val_loader, test_loader = make_loaders(fold=1, data_dir='processed', use_lowfi=True)
    for batch in train_loader:
        image, lowfi, mask = batch['image'], batch['lowfi'], batch['mask']

Quick check (prints how many images each split has for every fold)
    python data.py --data_dir processed
'''

NUM_FOLDS = 5
VAL_SPLIT = 0.8     # BUS-Set --> 80% train, 20% val (from the 4 non-test folds)
SPLIT_SEED = 0      # BUS-Set --> shuffle(DATA_IDS, random_state=0)


# read the image names in one fold sheet --> as strings, so '100149' and 'benign (191)' work the same
def read_fold(splits_dir, fold):
    sheet = pd.read_excel(os.path.join(splits_dir, f"FOLD_{fold}.xlsx"))
    return [str(name) for name in sheet["Name"]]


# BUS-Set split --> test = this fold, train/val = the other folds shuffled & split 80/20
def get_fold_ids(fold, splits_dir="splits"):
    train_val_ids = []
    for k in range(1, NUM_FOLDS + 1):
        if k != fold:
            train_val_ids += read_fold(splits_dir, k)
    train_val_ids = shuffle(train_val_ids, random_state=SPLIT_SEED)

    n_train = int(round(len(train_val_ids) * VAL_SPLIT))
    train_ids, val_ids = train_val_ids[:n_train], train_val_ids[n_train:]
    test_ids = read_fold(splits_dir, fold)
    return train_ids, val_ids, test_ids


# keep only the images that preprocessing has built so far
# --> folds list all 4 datasets, but UDIAT / OASBUD may not be in processed/ yet
def keep_available(ids, images_dir):
    available = [i for i in ids if os.path.exists(os.path.join(images_dir, i + ".png"))]
    return available, len(ids) - len(available)


class BUSDataset(Dataset):

    def __init__(self, ids, images_dir, masks_dir, lowfi_dir=None, augment=False):
        self.ids = ids
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.lowfi_dir = lowfi_dir
        # BUS-Set augmentation --> training set gets an extra vertically flipped copy of every image
        self.augment = augment

    def __len__(self):
        return len(self.ids) * 2 if self.augment else len(self.ids)

    # 3-channel image, values 0-1 --> tensor (3, H, W)
    def load_image(self, folder, name, flip):
        image = cv2.imread(os.path.join(folder, name + ".png"))     # always 3 channels (lowfi is saved as grayscale)
        if flip:
            image = cv2.flip(image, 0)
        image = image.astype(np.float32) / 255.0
        return torch.from_numpy(image.transpose(2, 0, 1).copy())

    def __getitem__(self, index):
        name = self.ids[index % len(self.ids)]
        flip = index >= len(self.ids)   # second half of an augmented dataset = flipped copies

        mask = cv2.imread(os.path.join(self.masks_dir, name + ".png"), cv2.IMREAD_GRAYSCALE)
        if flip:
            mask = cv2.flip(mask, 0)
        mask = (mask >= 1).astype(np.float32)   # masks are saved as 0/255 --> 0/1

        item = {
            "id": name,
            "image": self.load_image(self.images_dir, name, flip),
            "mask": torch.from_numpy(mask),
        }
        if self.lowfi_dir is not None:
            item["lowfi"] = self.load_image(self.lowfi_dir, name, flip)
        return item


# build train / val / test loaders for one fold
# use_lowfi --> also load the low-fidelity image (DeltaSegment); leave False for U-Net
def make_loaders(fold, data_dir="processed", splits_dir="splits", use_lowfi=False,
                 lowfi_name="lowfi", batch_size=16, num_workers=0):
    images_dir = os.path.join(data_dir, "images")
    masks_dir = os.path.join(data_dir, "masks")
    lowfi_dir = os.path.join(data_dir, lowfi_name) if use_lowfi else None

    loaders = []
    for split, ids in zip(["train", "val", "test"], get_fold_ids(fold, splits_dir)):
        ids, missing = keep_available(ids, images_dir)
        if missing:
            print(f"fold {fold} {split}: skipping {missing} images not in {images_dir} (dataset not built yet)")
        is_train = split == "train"
        dataset = BUSDataset(ids, images_dir, masks_dir, lowfi_dir, augment=is_train)
        loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=is_train, num_workers=num_workers))
    return loaders


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="processed")
    parser.add_argument("--splits_dir", default="splits")
    args = parser.parse_args()

    images_dir = os.path.join(args.data_dir, "images")
    for fold in range(1, NUM_FOLDS + 1):
        counts = [len(keep_available(ids, images_dir)[0]) for ids in get_fold_ids(fold, args.splits_dir)]
        print(f"fold {fold}: train {counts[0]} (x2 with flips), val {counts[1]}, test {counts[2]}")
