import os
import cv2
from ultralytics import YOLO

THRESHOLD_MIN = 500
THRESHOLD_MAX = 20000
MODEL_PATH = "AICUP_Exp/yolov10_aug/weights/best.pt"
TEST_SOURCE = "AorticValve/images/test"
OUTPUT_DIR = "inference_result_filtered"

def area_filter(boxes):
    valid = []
    for box in boxes:
        x1, y1, x2, y2 = box[:4].cpu().numpy()
        area = (x2 - x1) * (y2 - y1)
        if THRESHOLD_MIN < area < THRESHOLD_MAX:
            valid.append([int(x1), int(y1), int(x2), int(y2)])
    return valid

def run():
    model = YOLO(MODEL_PATH)
    results = model.predict(source=TEST_SOURCE, conf=0.25, save=False)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for r in results:
        img = r.orig_img.copy()
        for box in area_filter(r.boxes.xyxy):
            cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.imwrite(os.path.join(OUTPUT_DIR, os.path.basename(r.path)), img)

if __name__ == "__main__":
    run()
