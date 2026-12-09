# Mask Wearing Detection

Object detection pipeline using Ultralytics YOLO26 (`0: with_mask`, `1: without_mask`).

## Setup (Windows / CUDA)

1. Create an isolated Python 3.12 environment at `.venv` (e.g. via Conda or `py -3.12 -m venv .venv`):
   ```powershell
   conda create -p .venv python=3.12 -y
   ```
2. Install PyTorch with CUDA support:
   ```powershell
   .\.venv\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```
3. Install project dependencies:
   ```powershell
   .\.venv\python.exe -m pip install -r requirements.txt
   ```
4. Verify CUDA and Ultralytics:
   ```powershell
   .\.venv\python.exe -c "import torch,ultralytics;from ultralytics import YOLO;print(torch.cuda.is_available(),ultralytics.__version__);YOLO('yolo26n.pt')"
   ```

## Pipeline

- **Data Preparation:** `src/prepare_data.py` (TBD)
- **Exploratory Data Analysis:** `src/eda.py` (TBD)
- **Training:** `src/train.py` (TBD)
- **Evaluation:** `src/evaluate.py` (TBD)
- **Inference & Demo:** `src/predict.py`, `app/app.py` (TBD)
