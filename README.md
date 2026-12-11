# AI Accident Detector

Upload CCTV footage, and the app finds road accidents, cuts a 10-second clip around each one
(5 s before to 5 s after), and draws a red circle on the accident scene.

Results are **suggestions for human review, not confirmed accidents**.

## What it does

1. Upload a video (MP4, AVI or MOV).
2. Click **Detect Accident**.
3. The app tracks people and vehicles, looks for accident evidence, and finds where it happened.
4. You get one playable, downloadable clip per accident, with the accident time and clip length.
   If nothing is found it says "No accident detected." and creates no clip.

## Example result

Input: a 29.6 s CCTV clip of a road crash (a motorcycle goes down at about 15 s).
Output: one clip, **00:00:10 - 00:00:20 (10 seconds)**, accident time **00:00:15**, rated
*possible (needs review)*. The frames below come from the generated clip.

| Before the accident (video 13 s) | Impact (video 15 s) | Aftermath (video 17 s) |
|---|---|---|
| ![before](docs/results/1-before-accident.jpg) | ![impact](docs/results/2-impact.jpg) | ![aftermath](docs/results/3-aftermath.jpg) |

- No circle is drawn before the accident.
- The red circle encloses the fallen rider and motorcycle, the contact point and the nearby vehicles.
  The system could not tell which vehicle caused the crash, so it marked the whole scene and blamed none.
- The circle stays on the crash site for the rest of the clip.

The source footage is a road-safety video from Cyberabad Traffic Police. It is used here only as a test
example and is not included in this repository (only these three frames are).

## Requirements

- Windows, macOS or Linux, **Python 3.11**
- About 2 GB of free disk space (PyTorch, models, FFmpeg)
- No GPU needed (runs on CPU; about 17-37 minutes of processing per hour of video)

## Setup (first time only)

Run these from the project folder.

**1. Create a virtual environment and activate it**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS/Linux: `python3 -m venv venv && source venv/bin/activate`

**2. Install CPU PyTorch first** (small wheel, avoids the huge GPU build)

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**3. Install Ultralytics without its dependencies** (so it does not replace the headless OpenCV)

```powershell
pip install --no-deps ultralytics
```

**4. Install the rest**

```powershell
pip install -r requirements.txt
```

**5. Get the model files** into the `models/` folder (created automatically on first run)

| File | Where it comes from |
|------|---------------------|
| `yolo11n.pt` | Downloaded automatically by Ultralytics on first use |
| `yolo11n-pose.pt` | Downloaded automatically on first use (about 6 MB) |
| `crash_detector_3dresnet_jit.pt` | **Download manually** from Hugging Face: `HaniaRuby/crash-detector-3dresnet` (MIT licence). Save it as `models/crash_detector_3dresnet_jit.pt` |

The crash classifier is only a second opinion. If its file is missing, detection still runs on
the rules alone. An event then reaches `likely` only when two independent signals agree,
not through the classifier vote, so download it for full results.

## Run

```powershell
python app.py
```

Open <http://127.0.0.1:8000/>.

If your system drive is nearly full, point temporary files at another drive first:

```powershell
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"
```

## Using the app

- Choose or drop a video, check the file name and size, then press **Detect Accident**.
- Stages shown: Uploading video, Processing video, Detecting possible accidents,
  Generating accident clips, Completed.
- Each result card shows the accident time (for example `00:00:15`), the clip range
  (`00:00:10 - 00:00:20`), the clip length, a player and a **Download clip** button.
- Accidents near the start or end of the video are clamped to the video
  (3 s gives 0-8 s; 58 s in a 60 s video gives 53-60 s).
- Detections of the same incident whose windows overlap become one clip.
- A technical page with frames, detections and tracking details is still available at `/advanced`.

## Settings

The page shows the current defaults read-only. To change them, edit `cctv/config.py` or set
environment variables:

| Setting | Default | Variable |
|---------|---------|----------|
| YOLO model | `yolo11n` | `config.YOLO_MODEL` |
| Detection confidence | 0.40 | `config.YOLO_CONFIDENCE` |
| Tracking FPS | 5 | `config.TRACK_SAMPLE_FPS` |
| Classifier threshold | 0.70 | `CCTV_CLASSIFIER_THRESHOLD` |
| Pose check on/off | on | `CCTV_POSE=0` to disable |
| Models folder | `models/` | `CCTV_MODELS_DIR` |
| Classifier weights | `models/crash_detector_3dresnet_jit.pt` | `CCTV_CLASSIFIER_WEIGHTS` |
| Clips folder | `storage/accident_clips/` | `CCTV_CLIPS_DIR` |

## How it works

- **Tracking:** YOLO11n + ByteTrack follow people, bicycles, cars, motorcycles, buses and trucks.
- **Evidence:** collision, fall / rider separation, person-vs-vehicle, overturn (experimental)
  and abnormal stop (supporting only). No single signal confirms an accident.
- **Levels:** `possible` (one primary signal) or `likely` (two independent signals, or one signal
  plus the classifier). It is never "confirmed".
- **Second opinions:** a pretrained 3D-ResNet classifier (unvalidated) and a pose check
  for people.
- **Location:** the circle encloses the victim, the other party and the impact point. If it
  cannot tell which vehicle caused the crash, it marks the whole scene without blaming one.
  If the location is unreliable, no circle is drawn and the UI says so.
- **Clips:** cut with FFmpeg (H.264 + AAC), keeping the original resolution, frame rate and audio.

## Tests

```powershell
python -m pytest -q
```

Add `CCTV_POSE=0` to skip the pose model. The suite mixes synthetic scenarios with a few tests that
use the real models. The test that uses a real accident clip needs that video on your machine and is
skipped without it.

## Limitations

- Validated on one real clip only; other scenarios (pedestrians, bicycles, overturns, night,
  crowded traffic) are untested on real footage.
- Crashes with no tracked vehicle or person (for example a lone car hitting a wall) are not detectable.
- The accident timestamp is an estimate and can be a fraction of a second early.
- If two vehicles are equally close to the fallen party, the circle covers both and blames neither.
- One video is processed at a time.

## Project layout

```
app.py               Flask app and routes
cctv/                detection, tracking, evidence, localisation, clip export
templates/app.html   the simple UI (index.html is the /advanced page)
tests/               pytest suite
storage/             uploads and results (ignored by git)
models/              model weights (ignored by git)
```
