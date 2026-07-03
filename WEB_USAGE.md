# Streamlit Web Demo Usage

## 1. Prepare a Model

The web app searches for weights in this order:

1. `PPE_MODEL_PATH` environment variable.
2. `weights/yolov8s_caa_p2_locft_best.pt`
3. `weights/yolov8s_caa_p2_best.pt`
4. `weights/author_best.pt`

Example:

```powershell
$env:PPE_MODEL_PATH="D:\path\to\best.pt"
```

Model weights are ignored by git and should not be committed to the repository.

## 2. Create the Environment

```powershell
cd D:\ML\ppe-project
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-web.txt
```

Python 3.10 or 3.11 is recommended.

## 3. Start the Website

```powershell
streamlit run web_app.py
```

Open:

```text
http://localhost:8501
```

## 4. Demo Flow

1. Select a model and inference device in the sidebar.
2. Upload a JPG/PNG/WEBP image or capture one from the camera.
3. Check the image quality pre-check: resolution, brightness and sharpness.
4. Run YOLOv8s-CAA-P2-LocFT detection.
5. Review detection boxes, violation warnings and class-level details.
6. Download the annotated result image.

## 5. Notes

- Use `CPU` or `Auto` if the computer does not have a CUDA GPU.
- Increase the inference size or lower the confidence threshold if small distant objects are missed.
- TensorRT `.engine` files are strongly tied to the GPU, CUDA and TensorRT runtime used during export. For local demos, `.pt` weights are more portable.
