<h1 align="center">GestureX</h1>

<p align="center">
  A browser-based American Sign Language learning and fingerspelling demo.
  Recognize hand signs, build words, and explore interactive learning tools.
</p>

<p align="center">
  <img src="https://img.shields.io/github/license/Knockoffbot/asl-studio-final?style=for-the-badge" alt="MIT License">
  <img src="https://img.shields.io/github/stars/Knockoffbot/asl-studio-final?style=for-the-badge" alt="GitHub stars">
  <img src="https://img.shields.io/github/last-commit/Knockoffbot/asl-studio-final?style=for-the-badge" alt="Last commit">
  <img src="https://img.shields.io/github/repo-size/Knockoffbot/asl-studio-final?style=for-the-badge" alt="Repository size">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Interface-Browser-blue?style=flat-square" alt="Browser app">
  <img src="https://img.shields.io/badge/Recognition-MediaPipe-4285F4?style=flat-square" alt="MediaPipe">
  <img src="https://img.shields.io/badge/Models-Python%20%2B%20JavaScript-3776AB?style=flat-square" alt="Python and JavaScript">
</p>

---

> **A learning prototype, not a complete sign-language translator.** ASL uses grammar, facial expression, and context that this project does not fully capture. Predictions can be wrong and should not be used as a substitute for communication with a fluent signer or qualified interpreter.

## What it can do

- **Fingerspelling:** recognize 24 static letter handshapes from a webcam and combine them into text.
- **Personalized signs:** record examples in **Teach a sign** to help adapt predictions.
- **Numbers and calculator:** recognize ASL digit handshapes and use recorded gestures for arithmetic.
- **Motion words:** classify recorded sign motion when enough examples are available; otherwise compare against templates.
- **Learn and Quiz:** practice signs with the built-in learning and quiz sections.
- **Speech and expression:** read text aloud and optionally adjust speech based on facial-expression estimates.
- **Model tools:** inspect model metrics, verify browser inference, and export motion captures.

## Quick start

### Requirements

- Python 3
- A modern browser with webcam support
- Webcam permission for live recognition

### Windows

1. Download or clone this repository.
2. Double-click `start.bat`.
3. Open [http://localhost:8000](http://localhost:8000) if it does not open automatically.
4. Select **Start camera** and allow camera access.

### macOS and Linux

```bash
git clone https://github.com/Knockoffbot/asl-studio-final.git
cd asl-studio-final
python3 -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000) and select **Start camera**.

Hand tracking uses the bundled MediaPipe files in `vendor/` and `models/`. The emotion feature downloads a MediaPipe face model the first time it is used. To use that feature offline, place `face_landmarker.task` in `models/`.

## How recognition works

```text
Webcam
  └─ MediaPipe Hand Landmarker → 21 hand landmarks
       └─ normalized hand features → neural network → smoothed predictions
            └─ hold to confirm → text → optional speech
```

The letter classifier is trained in Python with scikit-learn. Its weights are exported to JSON and evaluated in plain JavaScript in the browser; TensorFlow is not required to run the app. Training augments samples with hand-angle changes, mirroring, perspective variation, and landmark noise.

The letter network has 63 input features and layers of 128, 64, and 24 units. ASL digits are estimated with geometry rules. Motion signs are represented as short landmark trajectories and can be classified with a trained word model or nearest-neighbor templates.

## Model results

The bundled figures are reported by `python/train_models.py` and summarized in `models/report.json`.

| Evaluation | Previous k-NN model | Current network |
|---|---:|---:|
| Held-out letter test set | 99.2% | **99.6%** |
| Held-out set with rotation, mirroring, and noise | 78.8% | **99.6%** |
| 5-fold perturbed cross-validation | — | **98.0% ± 1.2%** |

The browser implementation matches Python on all 1,920 parity-check inputs (maximum probability difference: `9e-16`).

**Important limitations:** the letter dataset has few signers and a limited range of backgrounds, so real-world accuracy may be lower. The bundled word dataset has only one video per word, which is not enough to report reliable word-recognition accuracy. The digit rules recognized 223 of 240 digit-shaped letter samples (93%); this is a small evaluation set, not a general accuracy guarantee.

## Train or update the models

Install the Python dependencies:

```bash
python -m pip install -r python/requirements.txt
```

Download and prepare training data, then train:

```bash
cd python
python kaggle_to_asl_json.py --per-letter 300
python process_wlasl_words.py --words 30
python train_models.py
```

The scripts write prepared data under `data/` and model files under `models/`. To include signs exported from the app:

```bash
python train_models.py --letters ../data/asl-kaggle.json asl-my-signs.json
```

Reload the app after training. The **Model** tab displays the updated metrics and can check the browser's network against Python.

## Run the browser test

Install Playwright and its Chromium browser, then run the end-to-end checks from the repository root:

```bash
python -m pip install -r python/requirements.txt playwright
python -m playwright install chromium
python tests/test_app.py
```

The test checks Python/JavaScript model parity, digit rules, calculator behavior, camera startup, and a narrow mobile viewport.

## Project layout

| Path | Purpose |
|---|---|
| `index.html` | Browser app and interface |
| `models/` | Trained models, hand-tracking model, and evaluation report |
| `data/` | Bundled letter and motion-word samples |
| `python/` | Feature processing, dataset preparation, and model training |
| `tests/` | Browser end-to-end checks |
| `vendor/` | Bundled MediaPipe browser runtime |
| `start.bat`, `start.sh` | Local development server launchers |

## Data and camera

The app asks for camera access when you start recognition. Hand tracking runs in the browser with the bundled model and runtime. The face model is downloaded only when the emotion feature needs it, unless you provide a local copy as described above. Sign recordings and exports are intended for learning and model personalization; review your browser storage and exported files if you use personal data.

## License

Original project materials are licensed under the [MIT License](LICENSE). Bundled third-party software, models, and datasets may have separate terms; those terms take precedence for the applicable materials.
