# 🐶 Dog Breed Detection using YOLOv8

Object detection on the **6 Dog Breeds** dataset - draws a bounding box around a dog and names the breed.

**CSC 126 - Graphics and Visual Computing · Final Project**
Ariel Salubre · Section FNHX1 · Instructor: Lyndon Obenza
Caraga State University, College of Computing and Information Sciences

## Results

| Metric | Value |
|---|---|
| Precision | **0.868** |
| Recall | **0.809** |
| mAP50 | **0.899** |
| mAP50-95 | **0.701** |
| Inference speed | 10.3 ms/image (~97 FPS on RTX 4050) |
| Test split (126 images) | mAP50 **0.880** · mAP50-95 **0.702** |

Model: **YOLOv8s** (11.1M parameters) trained for 40 epochs at 640 px.

## Classes

Beagle · bullDog · corgi · goldenRetriever · husky · pomeranian

## Project structure

```text
.
├── app/                        # Streamlit application (5 pages)
│   ├── main.py                 # entry point + navigation
│   ├── dashboard.py            # home overview
│   ├── dataset_manager.py      # browse, filter, validate
│   ├── training.py             # live training dashboard
│   ├── evaluation.py           # metrics and graphs
│   ├── detection.py            # image / camera / video
│   └── ui.py                   # design system (CSS + icons)
├── scripts/
│   ├── validate_dataset.py     # data quality checks
│   ├── prepare_dataset.py      # audit + optional augmentation
│   ├── train_model.py          # YOLOv8 training
│   ├── run_training.py         # training supervisor (auto resume)
│   ├── evaluate_model.py       # metrics + per-class AP
│   ├── predict.py              # image / folder / video / webcam
│   ├── plot_training.py        # training curves from results.csv
│   ├── make_graphs.py          # confusion matrix, PR, F1 curves
│   └── make_report.py          # report -> DOCX + PDF
├── models/
│   └── best.pt                 # trained weights
├── results/
│   ├── graphs/                 # training and evaluation graphs
│   └── metrics/                # JSON metrics + dataset validation
├── dataset/
│   └── data.yaml               # class names + splits (images from Roboflow)
├── documentation/              # full report (MD/DOCX/PDF)
├── dog_breed_yolov8.py          # standalone train/predict script
├── CSC126_Final_Project_Dog_Breeds.ipynb
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
```

**Run the app**

```bash
streamlit run app/main.py
```

**Train** (40 epochs on GPU)

```bash
python scripts/train_model.py --data dataset/data.yaml --epochs 40 --batch 8 --device 0
```

**Evaluate**

```bash
python scripts/evaluate_model.py --weights models/best.pt --split val
```

**Predict on new images, video or webcam**

```bash
python scripts/predict.py --weights models/best.pt --source my_photos/ --conf 0.25
python scripts/predict.py --source clip.mp4
python scripts/predict.py --source 0
```

## Dataset

**6 Dog Breeds** - Roboflow Universe (`cv-project-v2`), version 1 - **CC BY 4.0**
https://universe.roboflow.com/cv-project-v2/6-dog-breeds

1,257 images (880 train / 251 valid / 126 test), 1,718 boxes, resized to 640x640.
The images are not included in this repository - download them from Roboflow; `dataset/data.yaml` is included.

## Notes

- Trained on an NVIDIA RTX 4050 Laptop GPU (6 GB).
- On this Windows machine: dataloader `workers=0`, and AMP/plots disabled (CUDA driver crashes).
- Built with [Ultralytics YOLOv8](https://docs.ultralytics.com), [Streamlit](https://streamlit.io) and OpenCV.
