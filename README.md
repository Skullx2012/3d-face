# Avatar Cam 3D

Turn on your webcam (or phone camera) and get a live **3D cartoon of yourself** that copies your
body, every finger and your face in real time. Drag with the mouse to spin
around it.

### 📱 Try it on your phone now: **https://skullx2012.github.io/3d-face/**

![Avatar Cam previews](docs/preview.png)

## Run it

**Windows:** download the repo (green **Code** button → **Download ZIP**),
unzip it, and double-click **`run.bat`**.

**Mac / Linux:** open a terminal in the folder and run `./run.sh`.

The first run sets everything up by itself, which takes a minute or two: it
creates a private Python environment in `.venv`, installs the packages and
downloads the tracking models (about 25 MB). After that it starts in a few
seconds.

You need [Python 3.9 or newer](https://www.python.org/downloads/) (64-bit)
and a webcam. On Windows, tick **"Add python.exe to PATH"** when you install
Python.

<details>
<summary>Manual setup (if you prefer)</summary>

```bash
python -m pip install -r requirements.txt
python avatar_cam.py
```
</details>

## 📱 Phone and tablet version (Android, iPhone, iPad)

The `docs/` folder holds a web app version that runs in the phone's browser.
It works on Android, iPhone and iPad, and on any computer with a modern
browser. To put it online for free with GitHub Pages:

1. In your GitHub repo, open **Settings → Pages**.
2. Under **Build and deployment**, choose **Deploy from a branch**, then pick
   branch **main** and click **Save**. Either folder works: `/ (root)` sends
   you straight on to the app in `/docs`.
3. After about a minute, the app is at
   `https://YOUR-USERNAME.github.io/YOUR-REPO-NAME/`.

Open that link on your phone, tap **Start camera** and allow camera access.
To install it like an app:

- **iPhone / iPad (Safari):** Share button → **Add to Home Screen**
- **Android (Chrome):** ⋮ menu → **Add to Home screen** / **Install app**

On the phone you can **drag** to spin, **pinch** to zoom and
**double-tap** to reset. The buttons at the top switch between front and back
camera, change colors, show the camera preview and tracking dots, take a photo
to share, and change quality. After the first visit it also works offline.
Tap the little camera picture in the corner to hide it. The screen stays on
while you use the app, and the camera comes back by itself after you switch apps.

Notes:
- The phone version uses the phone's GPU and lowers its own quality if it
  gets slow.
- Phones only allow the camera on `https://` pages. GitHub Pages is https, but
  opening `index.html` as a file won't work.
- iPhone and iPad need iOS / iPadOS 16.4 or newer.
- If the tracking acts strangely on a phone, add `?cpu` to the end of the
  link to skip the GPU. Add `?debug` to show timings.

## Controls (desktop version)

Click the window first so it receives your keys.

| Key | Action |
| --- | --- |
| Mouse drag | Rotate the 3D view (double-click resets it) |
| A / D | Turn left / right |
| W / S | Tilt |
| R | Reset the view |
| Space | Auto-spin |
| C | Change color theme (the first theme copies your real colors) |
| V | Side-by-side or cartoon only |
| L | Tracking dots on/off |
| O | Object detection on/off |
| P | Save a picture |
| + / - | Quality up / down |
| H | Show / hide help |
| Q or Esc | Quit |

## Options

```bash
python avatar_cam.py --camera 1          # use a different webcam
python avatar_cam.py --quality low       # auto (default), high, medium, low, potato
python avatar_cam.py --image photo.jpg --yaw 30   # 3D cartoon from a photo, turned 30°
```

With `run.bat` / `run.sh`, add the options after it, for example
`run.bat --camera 1`.

## What it tracks

- **Body:** shoulders, arms, hips, legs and feet in 3D. If your hips are out of
  view, for example when you sit at a desk, it estimates where they are.
- **Hands:** all five fingers on both hands.
- **Face:** your real face shape as a 3D mesh of 468 points, with head turn
  and tilt, blinks and winks, where you are looking, eyebrows, and an open
  mouth with teeth and tongue.
- **What's in front:** everything is sorted by depth, so a hand in front of
  your face or crossed arms are drawn in the right order. Body parts that are
  hidden (behind a desk, out of frame) are left out instead of flickering.
- **Hair (desktop version):** your real hair outline is measured from the
  camera with a hair/skin/clothes segmentation model. The 3D hair is
  reshaped to match it: volume on top, locks beside your face, hair falling
  over your chest, and long hair hanging down your back when you spin around.
  The status bar shows the length it measured (short, ear to chin, neck to
  shoulder, long, very long).
- **Colors:** the default theme copies your skin, hair and shirt colors from
  exactly the pixels the segmentation model marks as skin, hair and clothes.
- **Things around you (desktop version):** phones, cups, bottles, laptops,
  books, remotes, keyboards, scissors, apples, teddy bears and about 70 more
  everyday things, found with the open-source
  [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) detector (Apache-2.0)
  running on OpenCV, so nothing extra to install. High quality uses YOLOX-S
  (most accurate), Medium YOLOX-Tiny, Low and Potato YOLOX-Nano (fastest).
  Each thing shows up in the 3D scene as a cartoon prop in its real color,
  with a name tag: phones, laptops and TVs get a glowing screen, cups and
  bottles are round, bats, knives and spoons are sticks lying the right way.
  Something you hold moves with your hand. Something in front of your body is
  drawn in front of you. Press **O** to turn this off if you want more speed.

## Speed

- The trackers run in parallel. Object detection and hair measuring only run
  every few frames (things you hold follow your hand in between, and the hair
  shape moves with your head).
- The first run downloads the models once (about 75 MB on High quality, less
  on lower ones). A model for another quality level downloads in the
  background while the app keeps running.
- Finger tracking only runs when your hands are likely in view.
- The camera is read on its own thread, so you always see the newest frame.
- In `auto` quality (the default) it watches the frame rate and steps down
  through **High → Medium → Low → Potato** if your computer can't keep up.
  Potato uses a smaller image, a lighter body model and finger tracking every
  other frame, for old or slow laptops.

## Troubleshooting

- **"Could not open camera":** close other apps that use the camera (Zoom,
  Teams, the Camera app) and check your privacy settings. On Windows go to
  Settings → Privacy & security → Camera, and on Mac go to System Settings →
  Privacy & Security → Camera. If you have several cameras, try `--camera 1`.
- **It's slow:** press `-` a few times, or start with `--quality potato`.
- **The packages won't install:** update pip with
  `python -m pip install --upgrade pip` and try again. MediaPipe needs 64-bit
  Python.

## Privacy

Everything runs on your computer. Video never leaves it. The only internet
access is the one-time download of Google's MediaPipe tracking models.

## Built with

[MediaPipe](https://ai.google.dev/edge/mediapipe) (body, hand and face
tracking), [OpenCV](https://opencv.org/) and NumPy. The 3D drawing is done in
plain Python, so it needs no graphics card.
