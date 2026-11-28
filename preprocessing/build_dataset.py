import argparse
import os
import shutil

import cv2
import pandas as pd

'''
Usage
    python preprocessing/build_dataset.py --raw_dir raw --out_dir processed

Inputs --> the raw data from each dataset (BUSI & RODTOOK)
- Handling --> for each row in ALL_IMAGES, find corresponding image & mask --> add to images/ & masks/
- Resize --> resize all images to 224x224 using bilinear resize
Output --> images/ & masks/ directories containing resized images and masks with expected naming for BUS-Set training
'''


IMAGE_SIZE = 224

# Add BUSI data used in ALL_IMAGES to images and masks directories
# --> for each row in sheet with Origin_dataset == BUSI, process corresponding image & mask
def handle_busi(sheet, raw_dir, images_dir, masks_dir):
    busi_dir = os.path.join(raw_dir, 'BUSI', 'Dataset_BUSI_with_GT')
    rows = sheet[sheet["Origin_dataset"] == "BUSI"]

    for name in rows["Name"]:
        name = str(name)            # ex) 'benign (1)'
        folder = name.split(" ")[0] # --> 'benign' or 'malignant'

        # BUSI dataset is stored in 3 folders: benign, malignant, and normal
        # --> we only use from benign and malignant folders
        # find each image with that NAME, and corresponding mask with NAME+'_mask'
        image_path = os.path.join(busi_dir, folder, name + ".png")
        mask_path = os.path.join(busi_dir, folder, f"{name}_mask.png")

        if not os.path.exists(image_path) or not os.path.exists(mask_path):
            print("Missing: BUSI:", name)
            continue

        shutil.copy(image_path, os.path.join(images_dir, name + ".png"))

        # multi-lesion case --> some BUSI images have more than one lesion, saved as extra masks
        # ex) 'benign (4)_mask_1.png' && 'benign (4)_mask.png' --> using the 'benign (4)_mask.png'
        shutil.copy(mask_path, os.path.join(masks_dir, name + ".png"))


# Add RODTOOK data used in ALL_IMAGES to images and masks directories
def handle_rodtook(sheet, raw_dir, images_dir, masks_dir):
    rodtook_dir = os.path.join(raw_dir, 'RODTOOK', 'RODTOOK')
    rows = sheet[sheet["Origin_dataset"] == "RODTOOK"]

    for name in rows["Name"]:
        name = str(name)                # ex) '100149'
        # RODTOOK stored in 2 folders: images & masks [NAME used alone in both, no _mask]
        image_path = os.path.join(rodtook_dir, 'images', name + ".png")
        mask_path = os.path.join(rodtook_dir, 'masks', name + ".png")

        if not os.path.exists(image_path) or not os.path.exists(mask_path):
            print("Missing: RODTOOK:", name)
            continue

        shutil.copy(image_path, os.path.join(images_dir, name + ".png"))
        shutil.copy(mask_path, os.path.join(masks_dir, name + ".png"))


# Add BUS_UDIAT data used in ALL_IMAGES to images and masks directories
def handle_udiat(sheet, raw_dir, images_dir, masks_dir):
    udiat_dir = os.path.join(raw_dir, 'UDIAT', 'BUS')
    rows = sheet[sheet["Origin_dataset"] == "BUS_UDIAT"]

    for name in rows["Name"]:
        name = str(name)                # ex) '000123'
        # UDIAT stored in 2 folders: original & GT [NAME used alone in both, no _mask]
        image_path = os.path.join(udiat_dir, 'original', name.zfill(6) + ".png")
        mask_path = os.path.join(udiat_dir, 'GT', name.zfill(6) + ".png")

        if not os.path.exists(image_path) or not os.path.exists(mask_path):
            print("Missing: UDIAT:", name)
            continue

        shutil.copy(image_path, os.path.join(images_dir, name + ".png"))
        shutil.copy(mask_path, os.path.join(masks_dir, name + ".png"))


# Resize all images to 224x224 using bilinear resize & masks using nearest neighbor (preserve binary GTs)
def resize_folder(folder, read_mode, interpolation):
    for filename in os.listdir(folder):
        if not filename.endswith(".png"):   # skip files like DS_Store -> prevent crash
            continue
        path = os.path.join(folder, filename)
        img = cv2.imread(path, read_mode)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interpolation)
        cv2.imwrite(path, img)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--sheet", default="splits/ALL_IMAGES.xlsx")
    args = parser.parse_args()

    sheet = pd.read_excel(args.sheet)
    images_dir = os.path.join(args.out_dir, "images")
    masks_dir = os.path.join(args.out_dir, "masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    # copy and rename into images/ & masks/
    handle_busi(sheet, args.raw_dir, images_dir, masks_dir)
    handle_rodtook(sheet, args.raw_dir, images_dir, masks_dir)
    handle_udiat(sheet, args.raw_dir, images_dir, masks_dir)

    # resize all images to 224x224
    resize_folder(images_dir, cv2.IMREAD_COLOR, cv2.INTER_LINEAR)
    resize_folder(masks_dir, cv2.IMREAD_GRAYSCALE, cv2.INTER_NEAREST)

    # print number of images & masks --> for BUSI & RODTOOK: expecting 791 of each, plus 163 for UDIAT = 954
    print("Images:", len(os.listdir(images_dir)))
    print("Masks:", len(os.listdir(masks_dir)))
