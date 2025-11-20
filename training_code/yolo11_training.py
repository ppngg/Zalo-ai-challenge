import os
import json
import cv2
import random
import yaml
from tqdm import tqdm
from ultralytics import YOLO

# ============================
#  CONFIG
# ============================

BASE_DATASET_DIR = 'observing/train'
OUTPUT_DIR = 'yolo_dataset'
TRAIN_RATIO = 0.7
CLASS_ID = 0
CLASS_NAME = 'target_object'

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

seed_everything(42)


# ============================
#  HELPER FUNCTIONS
# ============================

def convert_to_yolo(box, img_w, img_h):
    x1, y1, x2, y2 = box
    dw = 1.0 / img_w
    dh = 1.0 / img_h

    x_center = (x1 + x2) / 2.0
    y_center = (y1 + y2) / 2.0
    width = x2 - x1
    height = y2 - y1

    return (
        x_center * dw,
        y_center * dh,
        width * dw,
        height * dh
    )


def process_frame(cap, frame_num, boxes, video_id, split_name, img_w, img_h, output_dir):
    output_images_dir = os.path.join(output_dir, 'images', split_name)
    output_labels_dir = os.path.join(output_dir, 'labels', split_name)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()

    if not ret:
        print(f"[Warning] Could not read frame {frame_num} in {video_id}")
        return

    basename = f"{video_id}_f{frame_num:06d}"
    img_path = os.path.join(output_images_dir, f"{basename}.jpg")
    label_path = os.path.join(output_labels_dir, f"{basename}.txt")

    cv2.imwrite(img_path, frame)

    with open(label_path, "w") as f:
        for box in boxes:
            x, y, w, h = convert_to_yolo(box, img_w, img_h)
            f.write(f"{CLASS_ID} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def create_dataset_yaml(output_dir):
    yaml_path = os.path.join(output_dir, 'dataset.yaml')

    content = {
        'train': os.path.abspath(os.path.join(output_dir, 'images/train')),
        'val': os.path.abspath(os.path.join(output_dir, 'images/val')),
        'nc': 1,
        'names': [CLASS_NAME]
    }

    with open(yaml_path, 'w') as f:
        yaml.dump(content, f, sort_keys=False)

    print(f"[OK] Created {yaml_path}")


# ============================
#  DATASET BUILDING
# ============================

def build_dataset():
    ann_path = os.path.join(BASE_DATASET_DIR, 'annotations', 'annotations.json')
    video_dir = os.path.join(BASE_DATASET_DIR, 'samples')

    if not os.path.exists(ann_path):
        raise FileNotFoundError(f"annotations.json not found at {ann_path}")

    os.makedirs(os.path.join(OUTPUT_DIR, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'labels/train'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'labels/val'), exist_ok=True)

    with open(ann_path, 'r') as f:
        records = json.load(f)

    for record in tqdm(records, desc="Building dataset"):
        vid = record['video_id']
        vid_path = os.path.join(video_dir, vid, 'drone_video.mp4')

        if not os.path.exists(vid_path):
            print(f"[Skip] Missing {vid_path}")
            continue

        cap = cv2.VideoCapture(vid_path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frames = {}
        for interval in record.get('annotations', []):
            for box_data in interval.get('bboxes', []):
                fnum = int(box_data['frame'])
                box = (
                    int(box_data['x1']),
                    int(box_data['y1']),
                    int(box_data['x2']),
                    int(box_data['y2'])
                )
                frames.setdefault(fnum, []).append(box)

        frame_items = list(frames.items())
        split_idx = int(len(frame_items) * TRAIN_RATIO)

        train_frames = frame_items[:split_idx]
        val_frames = frame_items[split_idx:]

        for fnum, boxes in train_frames:
            process_frame(cap, fnum, boxes, vid, 'train', w, h, OUTPUT_DIR)

        for fnum, boxes in val_frames:
            process_frame(cap, fnum, boxes, vid, 'val', w, h, OUTPUT_DIR)

        cap.release()

    create_dataset_yaml(OUTPUT_DIR)
    print("\n[OK] Dataset ready!\n")


# ============================
#  TRAIN YOLO
# ============================

def train_yolo():
    model = YOLO("yolo11n.pt")

    model.train(
        data=os.path.join(OUTPUT_DIR, "dataset.yaml"),
        epochs=50,
        imgsz=640,
        batch=64,
        lr0=0.001,
        mixup=0.1,
        degrees=15,
        shear=5,
        name="drone_training"
    )


if __name__ == "__main__":
    build_dataset()
    train_yolo()
