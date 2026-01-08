from ultralytics import YOLO

MODEL = "yolov10n.pt"
DATA = "aortic.yaml"
PROJECT = "AICUP_Exp"
NAME = "yolov10_aug"

def train():
    model = YOLO(MODEL)
    model.train(data=DATA, epochs=100, imgsz=512, batch=16, project=PROJECT, name=NAME, augment=True)

if __name__ == "__main__":
    train()
