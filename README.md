# Real-Time Webcam Human Eraser

An intelligent, real-time video processing pipeline that detects and erases humans from a live webcam feed, seamlessly reconstructing the background using a grid-based statistical background model.

## Features

- **YOLOv8 Segmentation**: Uses the ultra-fast `yolov8n-seg.pt` (Nano) instance segmentation model to detect and mask humans in real-time.
- **Statistical Background Reconstruction**: Maintains running mean and variance statistics per tile to model background colors and noise levels.
- **Consensus & Outlier Filtering**: Leverages standard deviation thresholds ($3\sigma$) to reject noisy observations and prevent human pixels from bleeding into the background memory.
- **Age-Based Confidence Maps**: Tracks background stability over time. Updates are locked until a region remains human-free for a set period, avoiding ghosting artifacts from moving subjects.
- **Stale Background Recovery**: Automatically detects and resets background regions when a permanent change is identified (e.g., a chair is removed or the lights turn on), immediately correcting ghost visual elements.
- **Feathered Edge Blending**: Softens transitions between the live camera and reconstructed background using blurred mask blending.

## Requirements

Ensure you have Python 3.8+ installed. The required packages are listed in `requirements.txt`.

## Setup Instructions

1. **Clone or navigate** to the project folder:
   ```bash
   cd "camera"
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - On Windows (PowerShell):
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - On Windows (Command Prompt):
     ```cmd
     .\venv\Scripts\activate.bat
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the script using the activated python interpreter:
```bash
python cam.py
```

### Controls
- **`ESC`**: Terminate the program and close all windows.
- **`r`**: Force-reset the background statistics and confidence maps to the current webcam frame.
- **`g`**: Toggle the visual grid overlay displaying the processing tile boundaries.
