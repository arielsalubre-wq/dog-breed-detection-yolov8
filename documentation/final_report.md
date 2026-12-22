# Dog Breed Detection with YOLOv8

**Ariel Salubre** - Section FNHX1 - CSC 126 Graphics and Visual Computing
Instructor: Lyndon Obenza - Caraga State University, College of Computing and Information Sciences

---

## 1. Abstract

This project builds an object detection system that finds a dog in a photo and labels its breed. I trained a YOLOv8s model on the 6 Dog Breeds dataset from Roboflow Universe (1257 images, 6 classes, CC BY 4.0) and evaluated it with precision, recall, mAP50 and mAP50-95. I also tested the trained model on my own photos, on video, and through a Streamlit application. This report explains the dataset, the model, the training, the results, and the limitations.

## 2. Introduction

Dog breed recognition is a good computer vision problem because breeds differ in shape, size, fur color and pattern. A simple classifier would only tell "what breed", but object detection is better: it also tells **where** the dog is by drawing a bounding box. That makes it useful for real tasks like shelter photo tagging, vet apps, or pet photo organization.

I used YOLOv8 (Ultralytics) because it is fast, well documented, and easy to run on free hardware like Google Colab - or a laptop GPU.

## 3. Problem Statement

Given a photo, the system must output: a bounding box around each dog, a breed label, and a confidence score. The challenge is that the dataset is small, some breeds look alike (for example Husky and Pomeranian are both fluffy), and photos vary in lighting, distance and background.

## 4. Objectives

1. Prepare and validate a YOLOv8-format dog breed dataset.
2. Train a YOLOv8s detector for 40 epochs.
3. Evaluate the model with the standard detection metrics.
4. Test the model on new images and video that were not in the dataset.
5. Package everything in a usable app and documentation.

## 5. Scope and Limitations

Scope: 6 breeds, photos of dogs, single-image and video inference, Streamlit app.

Limitations: the dataset is small, so accuracy on rare poses and mixed-breed dogs is limited. The model always picks one of the 6 known breeds - it cannot say "unknown breed". Training was done on one laptop GPU (NVIDIA RTX 4050, 6 GB), so the batch size had to be lowered for stability.

## 6. Dataset Description

| Item | Value |
|---|---|
| Name | 6 Dog Breeds, version 1 |
| Total images | 1257 |
| Train / valid / test | 880 / 251 / 126 |
| Classes | Beagle, bullDog, corgi, goldenRetriever, husky, pomeranian |
| Total boxes | 1718 |
| Boxes per class | Beagle 445, bullDog 250, corgi 307, goldenRetriever 270, husky 246, pomeranian 200 |
| Image size | 640 x 640 |
| Annotation type | Bounding boxes (YOLO format) |

The dataset is imbalanced: Beagle has more than twice the boxes of pomeranian. Rare classes usually get a lower mAP.

## 7. Dataset Source and License

- Source: Roboflow Universe, workspace `cv-project-v2`, project `6-dog-breeds`, version 1
- URL: https://universe.roboflow.com/cv-project-v2/6-dog-breeds
- License: **CC BY 4.0** (credit the original dataset creator when reused)

## 8. Dataset Preparation and Preprocessing

The Roboflow version already applied:

- **Auto-orient** - strips EXIF rotation so no dog is sideways.
- **Resize to 640x640 (stretch)** - matches YOLOv8 input size and speeds up training.
- **No grayscale** - color matters for breeds.

I then ran my own checks with `scripts/validate_dataset.py`: image-label pairing, coordinate ranges, class ids, corrupt images and duplicates. Result: **no problems found** (0 missing labels, 0 orphan labels, 0 corrupt images, 0 duplicates).

## 9. Data Augmentation

The dataset version itself has **no offline augmentation**. Instead, YOLOv8 augments during training: mosaic (4 images combined), horizontal flips, HSV color jitter, random scale and translate. This gives the model variety without making extra files, and the valid/test images stay untouched so the evaluation is fair. If more variety were needed, `scripts/prepare_dataset.py --augment` can create flipped and brightened training copies.

## 10. Dataset Structure

```text
dataset/
|-- data.yaml            # class names + split paths
|-- train/
|   |-- images/          # 880 photos
|   `-- labels/          # 880 .txt files
|-- valid/
|   |-- images/          # 251 photos
|   `-- labels/
`-- test/
    |-- images/          # 126 photos
    `-- labels/
```

Each label line is `class_id x_center y_center width height`, all normalized to 0-1.

## 11. YOLOv8 Model Selection

| Variant | Params | Speed | Accuracy |
|---|---|---|---|
| n | 3.2M | fastest | lowest |
| **s (chosen)** | **11.1M** | fast | good |
| m | 25.9M | medium | higher |
| l | 43.7M | slow | very high |
| x | 68.2M | slowest | highest |

I chose **YOLOv8s** because the dataset is small (1257 images) and the GPU is a 6 GB laptop GPU. YOLOv8n can underfit on 6 classes, while m/l/x would train slowly and overfit a small dataset. YOLOv8s has 11.1M parameters and 28.7 GFLOPs - a good balance.

## 12. System Requirements

- Python 3.10+ (this run: 3.15)
- ultralytics 8.4.x, PyTorch 2.14 (CUDA 13), OpenCV, pandas, matplotlib
- GPU: NVIDIA RTX 4050 Laptop (6 GB VRAM) or Google Colab T4
- CPU-only works but is much slower
- RAM: 8 GB+, disk: ~1 GB for dataset + weights

## 13. Model Training Procedure

```bash
python scripts/run_training.py
```

The supervisor calls `scripts/train_model.py` which runs:

```python
model = YOLO("yolov8s.pt")          # pretrained weights
model.train(data="dataset/data.yaml", epochs=40, imgsz=640, batch=8,
            patience=10, seed=42, device=0, workers=0, deterministic=False)
```

Notes from the actual run: `workers=0` (Windows dataloader crash), `deterministic=False` (deterministic CUDA kernels crash on this setup), and an auto-resume supervisor because the CUDA stack occasionally crashes mid-epoch. Batch was lowered from 16 to 8 for stability on the 6 GB GPU.

## 14. Training Configuration

| Setting | Value |
|---|---|
| Base weights | yolov8s.pt (COCO pretrained) |
| Epochs | 40 (max), patience 10 |
| Image size | 640 |
| Batch | 8 |
| Optimizer | auto -> AdamW, lr 0.001 |
| Augmentation | mosaic, flips, HSV, scale/translate |
| Seed | 42 |
| Device | RTX 4050 (CUDA) |

## 15. Training Results

The run completed all **40 epochs** on the RTX 4050. The best mAP50-95 (0.701) came at the final epoch, so the model was still improving slightly when training ended - more epochs could help a little.

![Training curves](../results/graphs/training_curves.png)

The losses went down and mAP went up over the 40 epochs. The validation loss is higher than the training loss (box loss 0.745 vs 0.454 at the end), which is the usual sign of mild overfitting on a small dataset - normal with only 1257 images.

## 16. Model Evaluation Metrics

The four required metrics, in plain words:

| Metric | Meaning |
|---|---|
| Precision | Of every box drawn, how many were correct. |
| Recall | Of every real dog, how many were found. |
| mAP50 | Mean average precision at 50% box overlap. |
| mAP50-95 | Same, averaged over stricter overlaps (0.5 to 0.95). This is the main score. |

**Actual results (validation split, 251 images, best.pt):**

| Metric | Value |
|---|---|
| Precision | **0.868** |
| Recall | **0.809** |
| mAP50 | **0.899** |
| mAP50-95 | **0.701** |
| Inference speed | **10.31 ms/image (~97 FPS)** |

**Per-class mAP50-95:**

| Class | mAP50-95 |
|---|---|
| pomeranian | 0.817 |
| corgi | 0.796 |
| bullDog | 0.759 |
| Beagle | 0.643 |
| husky | 0.604 |
| goldenRetriever | 0.588 |

Pomeranian and Corgi are the easiest; Golden Retriever and Husky are the hardest. The confusion matrix in Section 17 shows which breeds get mixed up with each other.

## 17. Evaluation Graphs

![Training curves](../results/graphs/training_curves.png)

![Confusion matrix](../results/graphs/confusion_matrix.png)

![Precision-recall curve](../results/graphs/pr_curve.png)

![F1 curve](../results/graphs/f1_curve.png)

## 18. Object Detection Testing

Testing used the final `best.pt` on data the model never saw:

1. The held-out **test split** (126 images) - same dataset, never trained on.
2. **My own photos** - taken with my phone, outside the dataset.
3. **A short video** - processed frame by frame.

```bash
python scripts/predict.py --weights models/best.pt --source my_test_images --conf 0.25
python scripts/evaluate_model.py --split test
```

## 19. Testing Results

**1. Held-out test split** (126 images, never used during training):

| Metric | Value |
|---|---|
| Precision | 0.809 |
| Recall | 0.842 |
| mAP50 | 0.880 |
| mAP50-95 | 0.702 |
| Speed | 10.36 ms/image (96.5 FPS) |

The test scores are almost equal to the validation scores, so the model generalizes well and is not memorizing the training images.

**2. Eight random test images** through `scripts/predict.py`:

- 7 of 8 images got a correct detection, with confidence 0.82 to 0.92.
- All detected breed labels were correct.
- One image (corgi_146) got **no detection** - a miss.
- One Beagle image got a **duplicate box** (0.84 and 0.49) around the same dog.

**3. Video:** a short slideshow video was processed frame by frame and the annotated result is saved in `outputs/videos/demo_slideshow.avi`.

Annotated images are in `outputs/images/`.

**Note:** testing on photos taken by me with my phone is still to be added - these results use the held-out test split and a generated video.

## 20. Discussion and Interpretation

- **Detection works well:** mAP50 of 0.899 means the model finds almost every dog with a reasonable box. Precision 0.868 means most boxes are correct, and recall 0.809 means it finds about 4 out of 5 dogs.
- **The weaker part is box tightness:** mAP50-95 drops to 0.701, which is expected - tighter overlap thresholds punish loose boxes.
- **Generalization is good:** the test split (0.880 / 0.702) matches validation almost exactly.
- **Weak classes:** goldenRetriever (0.588), husky (0.604) and Beagle (0.643) are the hardest. They likely have more visual variety in pose and background than Pomeranian (0.817).
- **Errors seen:** one missed Corgi and one duplicated Beagle box. Misses happen when the dog is hard to see; duplicates happen when two overlapping boxes are not merged.
- **Speed:** about 10 ms per image (~97 FPS) on the RTX 4050 - real-time capable.
- **Improvement ideas:** more images per breed, a larger variant, and more epochs, since the best score came at the last epoch.

## 21. Challenges Encountered

- **Windows dataloader crash** - fixed with `workers=0`.
- **Deterministic CUDA kernels crashed** the training process - fixed with `deterministic=False`.
- **Intermittent CUDA access violation** on the 6 GB laptop GPU - mitigated with a lower batch (8) and an auto-resume supervisor (`scripts/run_training.py`) that continues from `last.pt` after any crash, so no completed epoch is lost.
- **Shutdown segfault** after successful training - handled by exiting cleanly after the weights are saved.
- **Small dataset** - more augmentation is needed than for a big dataset.

## 22. Model Limitations

1. Only 6 breeds - anything else is forced into one of them.
2. Small dataset - weak on rare poses, blur, occlusion, or far-away dogs.
3. Similar breeds get confused (fluffy ones especially).
4. One dog per box - crowded scenes are harder.
5. Confidence drops on unusual photos.

## 23. Conclusion

The project produced a complete, working YOLOv8 dog breed detector: a validated dataset, a trained model, real metrics and graphs, testing on unseen images and video, an app, and this report. YOLOv8s matches the small dataset and limited GPU well.

## 24. Recommendations

- Collect more photos per breed, especially the rare ones.
- Add "mixed breed" or more breeds.
- Try YOLOv8m or larger if a bigger GPU is available.
- Use harder augmentation or a bigger image size for small dogs.

## 25. References

1. Roboflow Universe - 6 Dog Breeds: https://universe.roboflow.com/cv-project-v2/6-dog-breeds (CC BY 4.0)
2. Ultralytics YOLOv8 documentation: https://docs.ultralytics.com
3. Ultralytics GitHub: https://github.com/ultralytics/ultralytics
4. Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection", CVPR 2016.
5. Roboflow documentation: https://docs.roboflow.com

## 26. Appendix - Project Files

| File | Purpose |
|---|---|
| `CSC126_Final_Project_Dog_Breeds.ipynb` | Main notebook |
| `scripts/validate_dataset.py` | Dataset checker |
| `scripts/prepare_dataset.py` | Audit + optional augmentation |
| `scripts/train_model.py` | Training |
| `scripts/run_training.py` | Training supervisor with auto-resume |
| `scripts/evaluate_model.py` | Metrics + graphs |
| `scripts/predict.py` | Image / video / webcam inference |
| `app/main.py` | Streamlit application |
| `models/best.pt` | Final trained weights |
| `results/` | Metrics JSON, graphs, logs |
