import os
import cv2
import albumentations as A
from glob import glob
from tqdm import tqdm

DATA_ROOT = "AorticValve"
TRAIN_IMG_DIR = os.path.join(DATA_ROOT, "images/train")
TRAIN_LBL_DIR = os.path.join(DATA_ROOT, "labels/train")
AUG_IMG_DIR = os.path.join(DATA_ROOT, "images/train_aug")
AUG_LBL_DIR = os.path.join(DATA_ROOT, "labels/train_aug")

os.makedirs(AUG_IMG_DIR, exist_ok=True)
os.makedirs(AUG_LBL_DIR, exist_ok=True)

rotation_aug = A.Compose([
    A.Rotate(limit=360, p=1.0, border_mode=cv2.BORDER_CONSTANT, value=0)
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

def run_augmentation():
    img_paths = glob(os.path.join(TRAIN_IMG_DIR, "*.jpg"))
    for img_path in tqdm(img_paths):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        image = cv2.imread(img_path)
        if image is None: continue
        
        label_path = os.path.join(TRAIN_LBL_DIR, f"{stem}.txt")
        bboxes, cls_labels = [], []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    cls_labels.append(int(parts[0]))
                    bboxes.append([float(x) for x in parts[1:]])
        
        try:
            transformed = rotation_aug(image=image, bboxes=bboxes, class_labels=cls_labels)
            save_stem = f"{stem}_rot"
            cv2.imwrite(os.path.join(AUG_IMG_DIR, f"{save_stem}.jpg"), transformed['image'])
            with open(os.path.join(AUG_LBL_DIR, f"{save_stem}.txt"), 'w') as f:
                for cls, box in zip(transformed['class_labels'], transformed['bboxes']):
                    box = [min(max(x, 0.0), 1.0) for x in box]
                    f.write(f"{cls} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
        except Exception: pass

if __name__ == "__main__":
    run_augmentation()
