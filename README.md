# 🚩 Football Foul Detection System

An AI-powered system to detect fouls, guilty players, and victims in football match videos using YOLOv8.

## 🎯 Features

- **Multi-Class Detection**: Specialized in detecting `Foul`, `Guilty`, and `Victim` classes.
- **Enhanced Preprocessing**: Includes grayscale conversion, sharpening, and denoising for better detection in varied lighting.
- **Stable Detection Logic**: Uses a consecutive frame detection threshold to minimize false triggers.
- **Automatic Clip Extraction**: Saves foul events as separate MP4 clips with pre and post-event context.

## 📋 Requirements

- Python 3.8+
- OpenCV
- Ultralytics YOLOv8
- PyTorch
- NumPy

## 🚀 Installation

1. Clone this repository:
```bash
git clone https://github.com/Touseeq20/foul-detection.git
cd foul-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the trained model:
   - Place your `yolofoul.pt` model file in the root directory.

## 💻 Usage

### Basic Usage

```bash
python foul_detection.py
```

### Configuration

Edit the configuration section in `foul_detection.py`:

```python
video_path = r'path/to/your/video.mp4'  # Input video
model_path = 'yolofoul.pt'               # YOLOv8 model path
output_folder = 'outputdetection/foul'   # Output directory for clips
```

## 🔧 How It Works

1. **Preprocessing**:
   - Frames are converted to grayscale and sharpened to enhance player contact details.
   - Denoising is applied to reduce video noise.

2. **Detection**:
   - YOLOv8 model processes each frame to look for foul-related classes.
   - Detections are logged to track event windows.

3. **Clip Generation**:
   - When a foul is detected for 5+ consecutive frames, the system extracts a clip.
   - Each clip includes 5 frames before and 10 frames after the detection for full context.

## 📝 Technical Details

- **Model**: YOLOv8 Object Detection
- **Target Classes**: `Foul`, `Guilty`, `Victim`
- **Output**: MP4 foul clips
- **Preprocessing Pipeline**: Grayscale -> Gaussian Blur -> Weighted Sharpen -> FastNlMeans Denoising

## 📦 Dependencies

- opencv-python
- ultralytics
- torch
- numpy

## 👤 Author
- **Muhammad Touseeq AI/ML Engineer**
- GitHub: [@Touseeq20](https://github.com/Touseeq20)
