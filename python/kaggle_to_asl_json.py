"""Turn the Kaggle 'ASL Alphabet' images into hand-landmark samples for training.

    python kaggle_to_asl_json.py                      # downloads grassknoted/asl-alphabet with kagglehub
    python kaggle_to_asl_json.py C:/path/to/asl-alphabet --per-letter 300

Writes ../data/asl-kaggle.json. Then run train_models.py.
"""
import os, json, argparse, cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat
from asl_features import features

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SKIP = {"J", "Z", "NOTHING", "SPACE", "DEL"}          # J and Z are drawn in the air, so a photo can't show them


def find_train_dir(base):
    for root, dirs, _ in os.walk(base):
        if {"A", "B", "C"} <= {d.upper() for d in dirs} and "test" not in root.lower():
            return root
    raise SystemExit(f"No folder with A/B/C class folders found under {base}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir", nargs="?", help="folder of the downloaded dataset (omit to download with kagglehub)")
    ap.add_argument("-o", "--output", default=os.path.join(ROOT, "data", "asl-kaggle.json"))
    ap.add_argument("--per-letter", type=int, default=200, help="samples per letter (more = better model)")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "hand_landmarker.task"))
    a = ap.parse_args()
    if not a.dataset_dir:
        import kagglehub
        a.dataset_dir = kagglehub.dataset_download("grassknoted/asl-alphabet")
    train = find_train_dir(a.dataset_dir)
    opts = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=a.model), num_hands=1,
                                        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3)
    samples = []
    with vision.HandLandmarker.create_from_options(opts) as lm:
        for cls in sorted(d for d in os.listdir(train) if os.path.isdir(os.path.join(train, d))):
            if cls.upper() in SKIP:
                continue
            files = sorted((f for f in os.listdir(os.path.join(train, cls)) if f.lower().endswith((".png", ".jpg", ".jpeg"))),
                           key=lambda f: (len(f), f))                       # numeric order: A2 before A10
            step = max(1, len(files) // (a.per_letter * 3))                  # spread picks across the whole folder
            n = 0
            for f in files[::step]:
                if n >= a.per_letter:
                    break
                img = cv2.imread(os.path.join(train, cls, f))
                if img is None:
                    continue
                if max(img.shape[:2]) < 400:                                 # 200px photos: upscaling helps detection, features are scale-free
                    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                h, w = img.shape[:2]
                r = lm.detect(Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                if not r.hand_landmarks:
                    continue
                samples.append({"l": cls.upper(), "v": [round(float(x), 4) for x in features([r.hand_landmarks[0]], w, h)]})
                n += 1
            print(f"{cls}: {n}")
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    json.dump({"source": "Kaggle ASL Alphabet (features v2)", "samples": samples, "motions": []}, open(a.output, "w"))
    print("wrote", a.output, len(samples), "samples")


if __name__ == "__main__":
    main()
