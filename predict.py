import os
import json
import numpy as np
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import cv2

TEST_DATA_DIR = "/data/"
OUTPUT_PATH = "/result/submission.json"
CONF_THRES = 0.25

WEIGHT_1 = "/code/saved_models/best.pt"
WEIGHT_2 = "/code/saved_models/last.pt"


class DroneDetector:
    def __init__(self):
        self.model1 = YOLO(WEIGHT_1)
        self.model2 = YOLO(WEIGHT_2)

    def predict_streaming(self, frame_rgb_np, frame_idx):
        """
        Required by BTC: return [x1, y1, x2, y2] OR None
        """
        h, w = frame_rgb_np.shape[:2]

        res1 = self.model1(frame_rgb_np, conf=CONF_THRES, verbose=False)[0]
        res2 = self.model2(frame_rgb_np, conf=CONF_THRES, verbose=False)[0]

        boxes1 = res1.boxes.xyxy.cpu().numpy()
        scores1 = res1.boxes.conf.cpu().numpy()
        labels1 = res1.boxes.cls.cpu().numpy()

        boxes2 = res2.boxes.xyxy.cpu().numpy()
        scores2 = res2.boxes.conf.cpu().numpy()
        labels2 = res2.boxes.cls.cpu().numpy()

        if len(boxes1) == 0 and len(boxes2) == 0:
            return None

        boxes1_norm = boxes1 / np.array([w, h, w, h])
        boxes2_norm = boxes2 / np.array([w, h, w, h])

        fused_boxes, _, _ = weighted_boxes_fusion(
            [boxes1_norm.tolist(), boxes2_norm.tolist()],
            [scores1.tolist(), scores2.tolist()],
            [labels1.tolist(), labels2.tolist()],
            iou_thr=0.55,
            skip_box_thr=0.001
        )

        fused_boxes = fused_boxes * np.array([w, h, w, h])
        x1, y1, x2, y2 = fused_boxes[0]  # Only one object

        return [int(x1), int(y1), int(x2), int(y2)]


def run_inference():
    detector = DroneDetector()
    all_predictions = []

    video_folders = sorted([
        f for f in os.listdir(TEST_DATA_DIR)
        if os.path.isdir(os.path.join(TEST_DATA_DIR, f))
    ])

    for video_id in video_folders:
        video_path = os.path.join(TEST_DATA_DIR, video_id, "drone_video.mp4")
        if not os.path.exists(video_path):
            continue

        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        bboxes = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pred = detector.predict_streaming(rgb, frame_idx)

            if pred:
                x1, y1, x2, y2 = pred
                bboxes.append({
                    "frame": frame_idx,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })

            frame_idx += 1

        cap.release()

        detections_list = []
        if bboxes:
            detections_list.append({"bboxes": bboxes})

        all_predictions.append({
            "video_id": video_id,
            "detections": detections_list
        })

    os.makedirs("/result", exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(all_predictions, f, indent=4)

    print(f"[OK] Saved predictions to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_inference()
