# Gesture-Link: AI-Powered Contactless System Interface

Gesture-Link turns your webcam into a **contactless remote** using **only**:

- **OpenCV** for capture and classical image processing (background subtraction, skin segmentation, contours, morphology, optional optical flow)
- A **convolutional neural network (CNN)** built with **TensorFlow/Keras** for static gesture recognition
- **PyAutoGUI** for keyboard shortcuts and scrolling
- **pycaw** for Windows audio endpoint volume

This project **does not** use MediaPipe, hand landmark models, pose estimation APIs, or pretrained hand detectors. The hand region comes from **thresholding and contours** on YOUR segmented foreground.

---

## Folder structure

```
Gesture-Link/
├── dataset/
│   ├── fist/
│   ├── neutral/
│   ├── palm/
│   ├── peace/
│   ├── three/
│   └── thumbs_up/
├── models/                    # Created when you train (gesture_cnn.keras, class_names.json)
├── training_outputs/          # Plots + confusion matrix + classification_report.txt
├── src/
│   ├── constants.py           # Canonical class order (matches training labels)
│   ├── preprocess.py        # Background subtraction, skin mask, contour ROI, CNN tensor
│   ├── cnn_model.py         # Lightweight CNN definition
│   ├── motion_tracking.py   # Centroid / angle history + Farnebäck optical flow (dynamic cues)
│   └── gesture_actions.py   # Static + dynamic → volume, media keys, zoom, brightness, scroll
├── collect_dataset.py         # Record labeled samples from the webcam
├── train.py                   # Train + evaluate + save model
├── realtime.py                # Live inference + system control UI
├── requirements.txt
└── README.md
```

---

## Step-by-step setup (Windows)

### 1. Create a virtual environment (recommended)

```powershell
cd d:\Hand_Gesture
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Collect data (your lighting, your hand)

Run the collector and fill **every** class folder with several hundred images total (more is better).

```powershell
python collect_dataset.py --dataset dataset --camera 0
```

**Controls**

| Key | Class saved |
|-----|----------------|
| `1` | fist |
| `2` | neutral |
| `3` | palm |
| `4` | peace |
| `5` | three |
| `6` | thumbs_up |

- **`r`**: reset the background subtractor if the scene changed.
- **`q`**: quit.

**Tips**

- Use a **plain wall** behind your hand; avoid clutter.
- Press `r` after you step away so the background model learns a clean plate.
- Capture **neutral** with your hand outside the frame or relaxed at your side.
- For each gesture, hold it steady and press the number key a **few dozen times** from slightly different distances and angles.

### 3. Train the CNN

```powershell
python train.py --dataset dataset --epochs 40 --batch 32
```

Artifacts:

- `models/gesture_cnn.keras` — trained model
- `models/class_names.json` — label order for inference
- `training_outputs/training_history.png` — loss / accuracy curves
- `training_outputs/confusion_matrix.png`
- `training_outputs/classification_report.txt`

### 4. Run real-time control

```powershell
python realtime.py --model models/gesture_cnn.keras --camera 0 --width 640
```

- **`--width`**: smaller width (for example `480`) reduces CNN cost and helps stay under ~200 ms end-to-end on CPU laptops.

Press **`q`** to exit.

---

## Static gestures → actions

| CNN class | Action |
|-----------|--------|
| palm | Volume up (pycaw scalar volume) |
| fist | Volume down |
| peace | Zoom in (`Ctrl` + `=`) |
| three | Zoom out (`Ctrl` + `-`) |
| thumbs_up | Play / Pause (Windows multimedia VK) |
| neutral | No action |

---

## Dynamic gestures → actions (motion layer)

Dynamic cues use **the same segmented contour** as the CNN:

| Motion | How it is detected (no landmarks) | Action |
|--------|-------------------------------------|--------|
| Move left / right | Centroid drift over a short history (+ optical-flow assist) | Previous / Next track |
| Swipe up / down | Vertical centroid / flow velocity | Brightness ± (WMI PowerShell on Windows) |
| Rotate CW / CCW | Change in contour orientation from image moments | Scroll down / up |

Thresholds live in `MotionConfig` inside `src/motion_tracking.py`. Tune them if your FPS or distance differs.

---

## False-positive reduction (built in)

1. **Softmax smoothing** — exponential moving average over class probabilities (`realtime.py`).
2. **Multi-frame confirmation** — same predicted class must repeat across several frames (`StabilityFilter` in `gesture_actions.py`).
3. **Confidence threshold** — low-confidence frames reset the vote buffer.
4. **Cooldown timers** — separate cooldown for static gestures and dynamic motion events.

---

## Beginner-friendly concepts

### Why use a CNN for image-based gesture recognition?

Gestures are **spatial patterns** in pixels: finger poses change edges, holes, and silhouettes. A CNN learns **local textures and shapes** through convolutional filters, then combines them hierarchically. Unlike fixed rule-based templates, the CNN adapts to your lighting once you train on your own data.

### How does the CNN learn gesture shapes?

Convolution layers slide small filters over the image; early layers detect edges and blobs, deeper layers combine them into **parts of the hand pose**. Max pooling adds **translation tolerance**. Dropout reduces overfitting so the network generalizes to slight shifts you did not record.

### How does preprocessing help the CNN?

Raw RGB video varies with skin tone, white balance, and shadows. We convert to a **stable silhouette-like representation** (grayscale + blur + adaptive threshold on the cropped hand ROI) so the CNN sees **pose geometry**, not irrelevant color noise.

### How does dynamic movement work without MediaPipe?

MediaPipe gives landmarks; here we never estimate finger joints. Instead:

1. Find the largest skin / foreground blob (hand candidate).
2. Track **centroid** and **orientation** frame-to-frame.
3. Add **dense optical flow** inside the ROI as a velocity hint.

That is classical computer vision + temporal logic — no pretrained pose graph.

### How is real-time performance achieved?

- Small input size (`96×96` by default in `PreprocessConfig`).
- Lightweight CNN (`cnn_model.py`).
- Narrower processing width (`--width` on `realtime.py`).
- Direct `model(batch, training=False)` call instead of slower `predict` overhead where possible.

---

## Troubleshooting

- **No images found when training**: run `collect_dataset.py` first; confirm PNG/JPG files appear under each class folder.
- **Low accuracy**: collect more balanced data per class; tune `hsv_lower` / `hsv_upper` in `preprocess.py` for your skin tone and lighting.
- **Brightness keys do nothing**: external monitors sometimes ignore WMI brightness; laptops usually work. Run PowerShell as Administrator if policies block WMI.
- **Media keys**: implemented with Windows virtual key codes; other OS fallbacks are minimal—extend `gesture_actions.py` as needed.

---

## License & safety

PyAutoGUI failsafe is enabled (mouse in a corner abort). Test gestures away from destructive shortcuts in sensitive applications.

---

## Academic honesty note

This pipeline is appropriate for coursework demos. Performance depends entirely on **dataset quality** and **environment** (lighting, background). Expect to iterate on capture and thresholds.
