# AI CUP 2025 Fall - Aortic Valve Detection (YOLOv10)

**隊伍名稱：TEAM_8949**
**參賽隊員：王冠棕**
**競賽成績：Private Leaderboard mAP@0.5 = 0.9318**

本專案為 AI CUP 2025 秋季賽「電腦斷層心臟肌肉影像分割競賽 II － 主動脈瓣物件偵測」之解決方案。
本研究採用 **YOLOv10 (NMS-Free)** 作為核心偵測器，並結合 **0–360° 幾何資料增強** 與 **解剖先驗後處理 (Area Filtering)**。

## 📂 專案架構
- `Data_Augmentation.py`: [前處理] 360° 隨機旋轉資料增強
- `Train_YOLOv10.py`: [訓練] YOLOv10 模型訓練
- `Inference_Filter.py`: [推論] 面積過濾後處理
- `aortic.yaml`: 資料集設定
- `requirements.txt`: 環境需求

## 🚀 使用方式
1. 資料前處理: `python Data_Augmentation.py`
2. 模型訓練: `python Train_YOLOv10.py`
3. 推論: `python Inference_Filter.py`
