
# Vehicle Detection Streamlit App

Image-based vehicle detection using the supplied YOLO model.

## Features

- JPG / JPEG image uploads
- PNG image uploads
- BMP image uploads
- WEBP image uploads
- HEIC / HEIF image uploads
- AVIF image uploads
- TIFF / TIF image uploads
- GIF image uploads (first frame)
- Automatic EXIF orientation correction
- Adjustable confidence threshold
- Inference resolution up to 1280
- Vehicle counts by class
- Annotated image download (PNG)
- Detection results download (CSV)

## Resolution Information

Higher inference resolutions can help detect small or distant vehicles.

However, higher resolutions:
- Increase inference time.
- Consume more memory.
- Cannot restore details missing from low-resolution images.

The default inference resolution is 640.

## Windows Setup

### 1. Create virtual environment

```powershell
python -m venv venv
```

### 2. Activate virtual environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Run the application

```powershell
streamlit run app.py
```

## Project Structure

```text
vehicle_detection_streamlit/
│
├── app.py
├── best.pt
├── requirements.txt
├── packages.txt
└── README.md
```

Keep `best.pt` in the same directory as `app.py`.

## Streamlit Cloud Deployment

1. Create a GitHub repository.
2. Upload all five project files.
3. Open Streamlit Community Cloud.
4. Connect your GitHub repository.
5. Select `app.py` as the main file.
6. Click Deploy.

## Deployment Recommendation

Streamlit Cloud may run on CPU.

Start with inference resolution 640 and increase it when necessary.
