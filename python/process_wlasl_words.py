"""Turn WLASL videos into motion samples for the word model.

    python process_wlasl_words.py                                  # downloads risangbaskoro/wlasl-processed with kagglehub
    python process_wlasl_words.py D:/wlasl-processed --words 30 --per-word 20

Picks the words with the most videos actually present on disk (many WLASL links are dead),
uses each clip's frame_start/frame_end, tracks hands in VIDEO mode like the browser does,
and trims still frames the same way the app starts/stops a motion capture.
Writes ../data/asl-words-dataset.json. Then run train_models.py.
"""
import os, json, argparse, cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat
from asl_features import features, wrist4, trim_still, motion_vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def find(base, name):
    for root, _, files in os.walk(base):
        if name in files:
            return os.path.join(root, name)
    raise SystemExit(f"{name} not found under {base}")


def video_motion(path, opts, start=1, end=-1):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames, i = [], 0
    with vision.HandLandmarker.create_from_options(opts) as lm:       # fresh tracker per clip (VIDEO mode needs rising timestamps)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            i += 1
            if i < start or (end > 0 and i > end):
                continue
            h, w = fr.shape[:2]
            r = lm.detect_for_video(Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), int(i * 1000 / fps))
            if r.hand_landmarks:                                      # the app also only keeps frames with a hand
                hs = sorted(r.hand_landmarks, key=lambda h: h[0].x)[:2]
                frames.append((features(hs, w, h), wrist4(hs)))
    cap.release()
    frames = trim_still(frames)
    return motion_vector(frames) if len(frames) >= 10 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir", nargs="?", help="folder of the downloaded dataset (omit to download with kagglehub)")
    ap.add_argument("-o", "--output", default=os.path.join(ROOT, "data", "asl-words-dataset.json"))
    ap.add_argument("--words", type=int, default=30, help="how many words (glosses) to include")
    ap.add_argument("--per-word", type=int, default=20, help="max videos per word")
    ap.add_argument("--min-videos", type=int, default=4, help="skip words with fewer usable videos than this")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "hand_landmarker.task"))
    a = ap.parse_args()
    if not a.dataset_dir:
        import kagglehub
        a.dataset_dir = kagglehub.dataset_download("risangbaskoro/wlasl-processed")
    meta = json.load(open(find(a.dataset_dir, "WLASL_v0.3.json"), encoding="utf-8"))
    vdir = max((r for r, _, fs in os.walk(a.dataset_dir)), key=lambda r: sum(f.endswith(".mp4") for f in os.listdir(r)))
    have = lambda e: [i for i in e.get("instances", []) if os.path.exists(os.path.join(vdir, f"{i['video_id']}.mp4"))]
    ranked = sorted(meta, key=lambda e: -len(have(e)))
    opts = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=a.model), num_hands=2,
                                        running_mode=vision.RunningMode.VIDEO)
    motions, used = [], 0
    for e in ranked:
        if used >= a.words:
            break
        vids, got = have(e), []
        if len(vids) < a.min_videos:
            break
        for inst in vids[:a.per_word * 2]:
            if len(got) >= a.per_word:
                break
            v = video_motion(os.path.join(vdir, f"{inst['video_id']}.mp4"), opts, inst.get("frame_start", 1), inst.get("frame_end", -1))
            if v:
                got.append({"l": e["gloss"].upper(), "v": v})
        if len(got) >= a.min_videos:
            motions += got; used += 1
        print(f"{e['gloss']}: {len(got)} usable of {len(vids)} videos")
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    json.dump({"source": "WLASL (features v2)", "samples": [], "motions": motions}, open(a.output, "w"))
    print("wrote", a.output, len(motions), "motion samples for", used, "words")


if __name__ == "__main__":
    main()
