# Safety Analyzer

A computer vision-based safety monitoring application that detects people, tracks them, and identifies personnel entering a user-defined restricted area (Red Zone).

---

# Installation and Setup

## 1. Create a New Virtual Environment

It is recommended to create a dedicated Python virtual environment before installing dependencies.

### Windows

```bash
python -m venv vid_analyzer_env
vid_analyzer_env\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv vid_analyzer_env
source vid_analyzer_env/bin/activate
```

---

## 2. Install Project Requirements

Install all required packages using:

```bash
pip install -r requirements.txt
```

---

## 3. PyTorch Installation Notes

The project uses Ultralytics YOLO, which requires PyTorch.

If PyTorch installation causes issues or PyTorch is not installed automatically, install it manually:

```bash
pip install torch torchvision torchaudio
```

The application automatically checks for GPU availability and will:

* Use GPU acceleration when a compatible NVIDIA GPU is available.
* Fall back to CPU execution when GPU acceleration is unavailable.

---

## 4. Missing Dependency Installation

In some environments, certain dependencies may not be installed automatically.

If the application reports a missing package while running, install it manually using:

```bash
pip install <package_name>
```

Example:

```bash
pip install lap
```

After installation, rerun the application.

---

# Run and Use

## 1. Set the Video Path

At the top of the Python file, locate:

```python
video = r"dataset\outside_cam_train.mp4"
```

Replace this path with the path of your desired video if required.

---

## 2. Run the Application

```bash
python video_safe_analyzer.py
```

---

## 3. Define the Restricted Area (Red Zone)

After launching the application successfully, a frozen frame from the selected video will appear.

Create the restricted area by clicking points around the desired zone.

A minimum of four points is recommended to define the area accurately.

---

## Controls

### Add Points

* Left-click on the frame to place points.

### Undo Last Point

Press:

```text
z
```

(No Ctrl key required.)

Each press removes the most recently placed point.

### Save the Zone and Start Analysis

Press:

```text
s
```

This saves the selected polygon and starts video analysis.

---

## Exit

During video playback, press:

```text
q
```

to stop the application.

---

# Expected Results

The application performs the following tasks:

## People Detection

* Detects people visible in the video.
* Tracks detected individuals across frames.
* Displays the total number of detected people.

The count is displayed in the top-left corner of the window.

---

## Restricted Area Monitoring

* Detects when a person enters the user-defined Red Zone.
* Highlights people inside the restricted area.
* Displays the total number of people currently inside the restricted zone.

The violation count is displayed directly below the total people count.

---

## Output Video

A processed video is automatically generated and saved as:

```text
final_output.mp4
```

The output video contains:

* Person detection boxes
* Tracking IDs
* Restricted area overlay
* People count
* Restricted area violation count

---

# Performance

Performance may vary depending on system specifications.

The following factors can significantly improve processing speed:

* Availability of an NVIDIA GPU
* CUDA-enabled PyTorch installation
* Faster CPU
* Higher RAM capacity
* SSD storage

Systems without GPU acceleration will run entirely on CPU and may process frames more slowly.

Real-time performance depends on:

* Video resolution
* Number of people present
* Hardware specifications
* Background complexity

---

# Detection Limitations

Like all computer vision systems, detection quality depends heavily on video quality and environmental conditions.

Detection accuracy may decrease under conditions such as:

* Low-resolution video
* Heavy smoke
* Dusty environments
* Poor lighting conditions
* Shadows and glare
* Motion blur
* Camera vibration
* Partial occlusion of people
* People located far from the camera

Under these conditions, some detections may be missed or delayed.

---

# Application Summary

The Safety Analyzer provides:

* Person detection
* Person tracking
* Person counting
* User-defined restricted area monitoring
* Real-time violation detection
* Violation counting
* Video output generation

The application is designed to operate on both CPU-only and GPU-enabled systems, automatically selecting the most suitable processing device available.
