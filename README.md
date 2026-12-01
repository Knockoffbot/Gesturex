# ASL Studio

Real-time American Sign Language recognition in the browser. A trained neural network reads fingerspelled letters from your webcam and builds them into words and sentences, which it can read aloud. The app also:
- recognises ASL digits and runs a calculator from them
- matches motion words
- detects emotion from your face (and optionally from hand gestures)
- captures motion and exports it
- includes Learn and Quiz sections

## Run it

1. Install Python 3.
2. Double-click **start.bat** on Windows, or run `./start.sh` on Mac or Linux.
3. Open **http://localhost:8000** and select **Start camera**.

Hand tracking runs fully offline from the `vendor/` and `models/` folders. Emotion detection downloads MediaPipe's face model the first time, so it needs internet. You can also place `face_landmarker.task` in `models/` to run it offline.

## How it works

```
webcam → MediaPipe Hand Landmarker (21 3-D points per hand)
       → hand vector: wrist-relative, pixel-aspect, scaled to 1 (63 numbers)
       → neural network 63 → 128 → 64 → 24 (ReLU, softmax)   [models/letters_model.json]
       → smoothing across frames → hold-to-confirm → text → speech
```

- **Letters:** a multilayer perceptron trained in Python with scikit-learn. Its weights are exported to JSON, and the page runs the network in plain JavaScript, so no TensorFlow is needed. Training adds augmented copies of every sample (rotation, left-hand mirror, perspective stretch and landmark noise), so the model copes with different hand angles and with left-handed signers.
- **Personalisation:** letters you record in "Teach a sign" are blended into the network's prediction, and close matches get more weight.
- **Numbers:** ASL digit handshapes 0–10 are read with geometry rules. You can record signs named PLUS, MINUS, TIMES, DIVIDE, EQUALS and CLEAR to drive the calculator by gesture.
- **Motion words:** each sign becomes an 8-frame trajectory of 1040 numbers. With enough data, a word network is trained. Otherwise signs are matched against nearest-neighbour templates.
- **Emotion:** facial blendshapes are mapped by rules to happy, sad, angry, surprised or neutral. The detected emotion changes the speech pitch and rate.

## Measured accuracy

These figures come from `python train_models.py` and are listed in `models/report.json`.

| Letters (24 static letters) | Previous app (k-NN) | Trained network |
|---|---|---|
| Held-out test set | 99.2% | **99.6%** |
| Held-out set, rotated ±25°, mirrored, noisy | 78.8% | **99.6%** |
| 5-fold cross-validation, perturbed | – | **98.0% ± 1.2%** |

The JavaScript copy of the network gives the same outputs as Python on all 1,920 test inputs (the largest difference is 9e-16).

**Limits of these numbers:**
- **Signers:** the Kaggle letter dataset comes from very few signers against one background. Expect lower accuracy for a new person in a different room. To improve it, record about 40 samples of the letters it gets wrong, or retrain with your own data (see below).
- **Words:** the bundled word file has one video per word for 20 words, so word accuracy can't be measured. Building the word dataset from the full WLASL download fixes this.
- **Digits:** the digit rules read 223 of 240 (93%) digit-shaped letter samples as the right digit (B=4, D=1, F=9, O=0, V=2, W=6).

## Retrain with more data

```bash
cd python
pip install -r requirements.txt
python kaggle_to_asl_json.py --per-letter 300        # downloads Kaggle ASL Alphabet → ../data/asl-kaggle.json
python process_wlasl_words.py --words 30             # downloads WLASL → ../data/asl-words-dataset.json
python train_models.py                               # trains, evaluates, writes ../models/*.json
# add your own recordings (Export button in the app):
python train_models.py --letters ../data/asl-kaggle.json asl-my-signs.json
```

Reload the page after training to use the new models. The **Model** tab shows the new metrics, and **Run check** verifies the browser's copy of the network.

To run the automated end-to-end test: `pip install playwright && playwright install chromium && python tests/test_app.py`

## What changed from the previous version

- **Trained network:** a neural network with augmentation replaces raw nearest-neighbour matching (78.8% → 99.6% on the hard test set). Predictions are smoothed across frames, and the top 3 are shown live.
- **ASL digit handshapes:** 6–9 use thumb-touch shapes, replacing the old count of raised fingers.
- **Calculator:** negative numbers now work (3−5 = −2, then −2+3 = 1). Divide by zero shows a message and no longer corrupts the input. Malformed input is rejected.
- **Offline hand tracking:** MediaPipe and the hand model are bundled locally, with a CDN fallback. If the GPU isn't available, the app falls back to the CPU.
- **Python scripts:**
  - dataset paths are found automatically, and kagglehub downloads the data
  - `process_wlasl_words.py` picks the words with the most usable videos, uses each clip's start and end frames, tracks hands in VIDEO mode like the browser does, and trims still frames the same way the app does
  - `kaggle_to_asl_json.py` upscales the 200 px photos so more hands are detected
- **Shared features:** the feature code in Python and JavaScript is shared and checked to match. Rounding in the motion resampling now matches between the two.
- **Smaller fixes:** recording sampling no longer shares the main loop's counter. Word suggestions include the dataset's words. Motion-capture export holds 600 frames. Learned motion letters J and Z are added to the spelled word.
- **New pages:** a Model tab shows the pipeline, metrics, confusion matrix and limits, and a warning appears when the page is opened as a file instead of through the server.
