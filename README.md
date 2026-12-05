# YOLO-v8 Exploration: Inference & Transfer Learning for Object Detection

**Author:** M. Ghazel  
**Version:** 03-Dec-2026  
**Framework:** Python, PyTorch, Ultralytics YOLOv8  
**Task:** YOLO-v8 Exploration: Inference & Transfer Learning for Object Detection

## Objective and approach
Understand the motivation, architecture and inference pipeline of YOLO, then adapt COCO-pretrained YOLOv8n to a single-class hamster detector. Follow **concept → implementation → results → interpretation**.

| Phase | Learning outcome |
|---|---|
| YOLO | Understanding YOLO - You Only Look Once |
| Pretrained inference | Inspect boxes, classes, confidence and NMS |
| Transfer learning | Audit YOLO annotations, adapt pretrained weights and monitor validation |
| Evaluation | Compare AP across IoU thresholds and fixed-threshold matching |

Original YOLO (2016) used a 7×7 grid and a 7×7×30 output on VOC. YOLOv8 (2023) instead uses C2f/SPPF, multi-scale feature fusion and an anchor-free decoupled head. At 640 pixels, typical detection scales are 80×80, 40×40 and 20×20. We shall start with taking a deep dive into the foundation and architectecture of teh original YOLO.


## Understanding the original YOLO - You Only Look Once

### Overview

In this hands-on YOLO-v8 tutorial and hands-on proof of concept, we are going to understand the intuition and ideas behind the YOLO model. Imagine you are looking at the picture of a very busy street. The picture has cars, people, dogs and much more. Yur brain is amazing in understanding this picture. It can spot instantaneously almost every object, within less than a second. You don't have to look carefully and study every tiny part of the image in detail. You just looked once and boom! Your brain instantaneously locates where the car is, where the person is and where the dog is and even other micro details.

YOLO work exactly the same way, it stands for **You Only Look Once**. Instead of being confused by a picture, YOLO just looks at it once and detects the presents objects, identifies they are and localizes where they are. 

As illustrated in **Figure 1**, we shall explore YOLO and gain an in-depth of what YOLO exactly does and break down into this piece without delving into the complex mathematical theory under the hood. 

##### Figure 1 — YOLO: An overview.

<div align="center">
  <img 
    src="assets/01-Yolo-v8/Yolo-v8--Improved-Figure-01.jpg" 
    alt="Yolo-v8: Overview." 
    width="850" 
    style="border: 2px solid #d0d7de; border-radius: 8px; padding: 6px; background-color: #ffffff;"
  >
</div>

### Task of each grid cell

Let us start by examining the big picture of the YOLO and how it partition the input images into a fixed-size rectangular uniform grid. Supposed you have a square input image of size $448 \times 448$, as illustrated in **Figure 2**. Now, you partition it into a  $7 \times 7 grid$, which yields **49** square sub-images, of size $64 \times 64$. We shall refer to these sub-images as  **grid cells**. 

YOLO assigns each of these **49** grid cells a specific tasks to do:

* Check if there is a center point of any object inside the grid-cell?
* If so, then what is the object and how big is the object around it? 

Objects are typically bigger than the grid-cell and cover several neighboring grid cell. However, the center point of the object should be located in only one particular grid cell.

As illustrated in **Figure 2**, supposed we have located the object (dog) in a particular grid cell, called **responsible grid-cell**, which is particularly responsible for:

* Identifying the object 
* Detecting the location of the center of the object

It is like you're telling that grid-cell, since the object center belongs top you, tell everyone about the what you know about the object.

Instead of having the one detector trying to process everything in the entire image, you can now have the small 49 detectors working on the same thing at the same time. Each one watches its own area (grid-cell) and this is much faster and more efficient.

##### Figure 2 — YOLO: Task of each grid-cell.

<div align="center">
  <img 
    src="assets/01-Yolo-v8/Yolo-v8--Improved-Figure-02.jpg" 
    alt="Yolo: Task of each grid-cell." 
    width="850" 
    style="border: 2px solid #d0d7de; border-radius: 8px; padding: 6px; background-color: #ffffff;"
  >
</div>

### Output of each grid cell

#### Bounding-box

Now let us understand the what does the each grid-cell actually output: Each grid-cell should predict the two bounding boxes. One bounding box us expected to detect the tall objects like person and other bounding box should detect the objects, particularly wide objects like car.

By detecting the two bonding-boxes, the grid-cell can select which box shape fits better for the objects it is looking at. For each bounding box, the grid-cell outputs of five numbers:

* The $(x,y)$ position of the detected object center. These numbers tel where the center of the bounding box is located. These numbers are measured with-respect to the grid-cell itself, not with respect to the entire image. They are normalized within $[0, 1]$. For example, if $(x,y) = (0.5, 0.5)$ this means the that center of the object is exactly in the middle of my grid-cell, horizontally and vertically, not with respect to the entire image. 

* The $(h, w)$ height and width of the detected bounding-box. These numbers indicate how the wide and how tall the bounding box is. Unlike the position numbers $(x, y)$, $(h, w)$ are measured with respect to the entire image. They are normalized  within $[0, 1]$, just like the percentages. And for example, if $w=0.0$ indicated that the box is 30 percent of the image width. 

* Finally, the grid-cell also outputs the $confidence$, a single number with $[0, 1]$. Confidence measures the likelihood or probability that an object is present in that particular grid-cell and how accurate in the estimated bounding-box. Confidence is equal to zero,  means that there is nothing there and you can ignore it. Confidence is equal to one means that we are completely sure there is an object and the estimated bounding-box is perfectly accurate. Confidence code is actually the combination of two estimated metrics:
    * The probability of object is present with the grid-cell, which tells the  confidence that an object exists in this grid-cell or not, or whether the center of the object exists in this box.
    * The **Intersection over Union (IOU)**, which tells us how fitting is the estimated bounding-box to the object. 
    * Multiplying the 2 metrics yields that output confidence score. 

As detailed above, each and every grid cell will predict the two bounding-boxes, yielding  five numbers per each bounding-box, $(x, y, h, w, confidence)$, a total oof 10 number per grid-cell. This is just one part of the output, as the models needs to predict whether an object center exists or not, within the grid-cell, and how good is the estimated bounding-boxes. But one important thing which is still missing is what type of object is there in the detected bounding-box. That is where we have the class probabilities. This is the another part of the output.

##### Figure 3 — YOLO: Output of each grid-cell: Bounding-box.

<div align="center">
  <img 
    src="assets/01-Yolo-v8/Yolo-v8--Improved-Figure-03.jpg" 
    alt="Yolo: Output of each grid-cell: Bounding-box" 
    width="850" 
    style="border: 2px solid #d0d7de; border-radius: 8px; padding: 6px; background-color: #ffffff;"
  >
</div>

#### Class probabilities

The class probability should tell us what type of the detected object, whether it's a dog, a car, a bicycle, a person, etc. Hence each grid-cell will also predict what type of object it is. And it will return the probability of each and every possible object, which may be present within the grid-cell. In the original YOLO system, it was trained to detect 20 different types of object. Hence, the model should output 20 confidence values, which add up to me. If a YOLO model is trained to learn to detect 100 objects, then we are going to get the 100 class confidence values, summing to 1. In order to identify the most likely object present in the grid-cell, we can take the one with the maximum confidence value, and that will be the predicted class. As illustrated in **Figure 4**, the probability of the dog is 0.85, whereas for others it is less than 0.15. And hence it is very clear that the the model is 85 percent confident that the detected object is a dog.

##### Figure 4 — YOLO: Output of each grid-cell: Confidence.

<div align="center">
  <img 
    src="assets/01-Yolo-v8/Yolo-v8--Improved-Figure-04.jpg" 
    alt="Yolo: Output of each grid-cell: Confidence." 
    width="850" 
    style="border: 2px solid #d0d7de; border-radius: 8px; padding: 6px; background-color: #ffffff;"
  >
</div>


#### Consolidated output

Now let us consolidate all output together together. As we know that each and every grid cell, we're going to predict:

* The two output boxes and each boxes will have the five numbers, which is $(x, y, w, h, confidence)$. Together we're going to get the 10 values.
* The class probabilities, assumed to be for 20 classes. 

Thus, we obtain a total of 30 output values, for each grid-cell. 

Consolidating the output of all $7 \times 7 = 49$ grid-cells. Thus the final YOLO output tensor is as illustrated in **Figure 5**.

##### Figure 5 — YOLO: Consolidated output: Output tensor.

<div align="center">
  <img 
    src="assets/01-Yolo-v8/Yolo-v8--Improved-Figure-05.jpg" 
    alt="Yolo: Consolidated output." 
    width="850" 
    style="border: 2px solid #d0d7de; border-radius: 8px; padding: 6px; background-color: #ffffff;"
  >
</div>

### YOLO-v8 architecture

In the previous section, we discussed the big picture of the YOLO where the output tensor that we are going to get is $7 \ times 7 \ times 30$.  Now let us discuss how exactly we are going to reach out to 7x7x30 from the input image.

Now, let us discuss about YOLO architecture and see how $7 \times 7 \times 30$ output tensor is generated, from a given input image. 

As illustrate din **Figure 6**:

* **Step 1**: Resize the image to an assumed input size assumed to be of size $448 \times 448$:

    - Given an RGB image which is of any size and any width and height of the image. We need to convert that into 448x448x3. 
    - Previously, we explored ResNet and Vision Transformers, we have learned that the first step is we need to convert the image into $224v \times 224 \times 3$.
    - Input images of size $224 \times 224 \times 3$ are particularly used for the image recognition, for object detection, we need the input images with higher resolution .
    - This is the reason we resize any given image into the higher resolution: $448 \times 448 \times 3$.

* **Step 2**: Pass the pre-processed image to 24 convolutional layers to generate the feature map:

    - From the original paper, there are 24 convolutional layers.
    - And each and every layers will do the specific operation.
    - Usually the early layers detect edges and corners and the middle layers detect the shapes and textures and the last layers, or the particularly the deep layers, will actually try to learn the eyes, face, ears,for a person or the tires, wheels, and some lights for a car, etc.
    - At the end of the convolution layer, we're going to get the feature map, with size  $7 \times 7 \times 1024$.
    - One important detail is the activation function. Activation function plays a key role in the any kind of neural networks, and it obviously plays very key role in the YOLO model. The activation function is particularly used in the YOLO model, particularly in the convolution neural network is a **LeakyReLU** activation function.

* **Step 3:** The feature map is then passed to a fully connected neural network:
    - The feature maps is passed to the fully connected neural network.


* **Step 4:** Finally we get the output tensor.
    - Finally, we get the $7 \times 7 \times 30$ output tensor.


This is the complete architecture of the YOLO model.

Now let's pause and appreciate the design of the YOLO model and why it has performed so well for various object detection tasks. First let's try to compare this with the old object detection models:

* Before YOLO, there is some methods like **R-CNN**, which performs the object detection by scanning the entire image and returns thousands of small windows and thousands of small boxes and asking the question for each and every box, is there any object is present?. It's keep repeating this process over and over again, which computationally expensive. Typically, the inference frame-rate of R-CNN is about 0.5 frames per second. It's even less if you're not using the GPUs.

* Whereas in YOLO, it just looks at the whole image once divided into grid-cells and each and every cell directly outputs the bounding boxes and labels. The YOLO model frame rate is approximately 45 frames per second. YOLO-v8 us extremely fast and it has been one of the flagship models in object detection.

* Although we have new and efficient vision transformers models, YOLO-v8 is still considered among the top object detection models, due its comparatively higher accuracy and faster frame rate.

##### Figure 6 — YOLO-v8: Architecture.

<div align="center">
  <img 
    src="assets/01-Yolo-v8/Yolo-v8--Improved-Figure-06.jpg" 
    alt="Yolo-v8: Architecture." 
    width="850" 
    style="border: 2px solid #d0d7de; border-radius: 8px; padding: 6px; background-color: #ffffff;"
  >
</div>


## 2. Exploring YOLOv8: Inference & Transfer Learning

### 2.1. Pretrained YOLOv8 model inference using PyTorch
Load `YOLO('yolov8n.pt')`, predict on images at 640 pixels, confidence 0.25 and NMS IoU 0.7. Save annotated images and a CSV of boxes, classes and scores. The supplied notebook's inference cells were empty and the archive contains no separate COCO inference images. Therefore no measured pretrained inference performance or image table can be populated yet. New images will appear in `output/inference/`. COCO benchmark performance is not hamster performance.

### 2.2. Transfer learning and fine-tuning: hamster detection
The archived experiment initialized COCO weights and adapted the detector to class 0 (hamster). `freeze=0` requests no additional frozen modules; framework-specific fixed parameters may remain frozen. The supplied data YAML is normalized to absolute paths at runtime. Each annotation is `class cx cy w h`, normalized to image dimensions.

| Setting | Archived value |
|---|---|
| Model | yolov8n.pt |
| Epochs / batch / image size | 2 / 8 / 640 |
| Requested lr0 / weight decay | 0.01 / 0.0005 |
| Optimizer | auto |
| Seed / patience / freeze | 42 / 10 / 0 |
| Device | CPU |

## Archived experimental results — supplied run

| Split | Images | Boxes | Background-only images |
|---|---:|---:|---:|
| Train | 405 | 1135 | 0 |
| Validation | 39 | 39 | 0 |
| Test | 19 | 19 | 0 |

| Epoch | Train box loss | Train class loss | Train DFL | Val box loss | Val class loss | Val DFL | Val P | Val R | Val AP50 | Val AP50–95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.1068 | 1.9168 | 1.4784 | 2.0688 | 3.3915 | 2.7162 | 0.2813 | 0.3333 | 0.2321 | 0.0736 |
| 2 | 1.1003 | 1.6315 | 1.4444 | 1.7113 | 2.4690 | 2.3632 | 0.6517 | 0.7179 | 0.7284 | 0.3387 |

All six losses decreased; validation AP50 rose from 23.21% to 72.84% and AP50–95 from 7.36% to 33.87%. Two epochs are insufficient to establish convergence or absence of overfitting. The archived optimizer setting is `auto`, so requested `lr0` is not necessarily the effective initial rate.

| Independent test metric | Result |
|---|---:|
| Ultralytics precision | 60.03% |
| Ultralytics recall | 68.42% |
| AP50 | 68.50% |
| AP50–95 | 34.59% |
| F1 derived from reported P/R | 63.95% |
| Fixed confidence 0.25 / matching IoU 0.50: TP / FP / FN | 14 / 23 / 5 |
| Fixed-threshold precision / recall / F1 | 37.84% / 73.68% / 50.00% |

The two protocols use different operating points; AP integrates a precision–recall curve, not a single confidence threshold. The 33.91 percentage-point gap between AP50 and AP50–95 suggests localization quality remains a challenge. Of 37 retained predictions, 23 are unmatched. Six images have exactly one correct detection and no false positives; three images have no predictions. Two additional images have predictions but no IoU-qualified match. All 19 test images contain one labeled hamster; performance on negative-only scenes is unknown. No conventional classification accuracy is claimed.

The training set has 2.80 boxes per image versus 1.00 in validation/test; inspect annotation and augmentation effects before attributing this difference to scene content. The dataset export describes three augmented versions of source images. Split by original source before augmentation in future experiments. The small test set and single run limit generalization claims.

#### Custom diagnostic figures

| Figure | Interpretation |
|---|---|
| <img src="output/figures/test_gt_vs_predictions_5x5.png" width="550" alt="test_gt_vs_predictions_5x5"> | **test_gt_vs_predictions_5x5** — All 19 test images; orange reference boxes and cyan predictions. Blank panels are unused. |
| <img src="output/figures/train_ground_truth_grid.png" width="550" alt="train_ground_truth_grid"> | **train_ground_truth_grid** — Training annotation audit; inspect coverage and multiple boxes. |
| <img src="output/figures/training_curves.png" width="550" alt="training_curves"> | **training_curves** — Two-epoch learning diagnostics; losses fall and validation AP rises, but convergence is not established. |

#### Training and validation artifacts

| Figure | Interpretation |
|---|---|
| <img src="output/training/hamster_yolov8n/BoxF1_curve.png" width="550" alt="BoxF1_curve"> | **BoxF1_curve** — F1 versus confidence; select operating point on validation, not test. |
| <img src="output/training/hamster_yolov8n/BoxPR_curve.png" width="550" alt="BoxPR_curve"> | **BoxPR_curve** — Precision–recall curve; area summarizes AP at the plotted IoU criterion. |
| <img src="output/training/hamster_yolov8n/BoxP_curve.png" width="550" alt="BoxP_curve"> | **BoxP_curve** — Precision versus confidence; shows false-positive trade-off. |
| <img src="output/training/hamster_yolov8n/BoxR_curve.png" width="550" alt="BoxR_curve"> | **BoxR_curve** — Recall versus confidence; shows missed-object trade-off. |
| <img src="output/training/hamster_yolov8n/confusion_matrix.png" width="550" alt="confusion_matrix"> | **confusion_matrix** — Detection confusion matrix including background; normalized version shows proportions. Its matching settings may differ from custom fixed-threshold metrics. |
| <img src="output/training/hamster_yolov8n/confusion_matrix_normalized.png" width="550" alt="confusion_matrix_normalized"> | **confusion_matrix_normalized** — Detection confusion matrix including background; normalized version shows proportions. Its matching settings may differ from custom fixed-threshold metrics. |
| <img src="output/training/hamster_yolov8n/labels.jpg" width="550" alt="labels"> | **labels** — Training label distribution and geometry; inspect class and box-size imbalance. |
| <img src="output/training/hamster_yolov8n/results.png" width="550" alt="results"> | **results** — Two-epoch learning diagnostics; losses fall and validation AP rises, but convergence is not established. |
| <img src="output/training/hamster_yolov8n/train_batch0.jpg" width="550" alt="train_batch0"> | **train_batch0** — Augmented training batch for visual audit. |
| <img src="output/training/hamster_yolov8n/train_batch1.jpg" width="550" alt="train_batch1"> | **train_batch1** — Augmented training batch for visual audit. |
| <img src="output/training/hamster_yolov8n/train_batch2.jpg" width="550" alt="train_batch2"> | **train_batch2** — Augmented training batch for visual audit. |
| <img src="output/training/hamster_yolov8n/val_batch0_labels.jpg" width="550" alt="val_batch0_labels"> | **val_batch0_labels** — Reference annotations for corresponding evaluation batch. |
| <img src="output/training/hamster_yolov8n/val_batch0_pred.jpg" width="550" alt="val_batch0_pred"> | **val_batch0_pred** — Predicted boxes for qualitative localization and duplicate inspection. |
| <img src="output/training/hamster_yolov8n/val_batch1_labels.jpg" width="550" alt="val_batch1_labels"> | **val_batch1_labels** — Reference annotations for corresponding evaluation batch. |
| <img src="output/training/hamster_yolov8n/val_batch1_pred.jpg" width="550" alt="val_batch1_pred"> | **val_batch1_pred** — Predicted boxes for qualitative localization and duplicate inspection. |
| <img src="output/training/hamster_yolov8n/val_batch2_labels.jpg" width="550" alt="val_batch2_labels"> | **val_batch2_labels** — Reference annotations for corresponding evaluation batch. |
| <img src="output/training/hamster_yolov8n/val_batch2_pred.jpg" width="550" alt="val_batch2_pred"> | **val_batch2_pred** — Predicted boxes for qualitative localization and duplicate inspection. |

#### Held-out test artifacts

| Figure | Interpretation |
|---|---|
| <img src="output/predictions/test_validation/BoxF1_curve.png" width="550" alt="BoxF1_curve"> | **BoxF1_curve** — F1 versus confidence; select operating point on validation, not test. |
| <img src="output/predictions/test_validation/BoxPR_curve.png" width="550" alt="BoxPR_curve"> | **BoxPR_curve** — Precision–recall curve; area summarizes AP at the plotted IoU criterion. |
| <img src="output/predictions/test_validation/BoxP_curve.png" width="550" alt="BoxP_curve"> | **BoxP_curve** — Precision versus confidence; shows false-positive trade-off. |
| <img src="output/predictions/test_validation/BoxR_curve.png" width="550" alt="BoxR_curve"> | **BoxR_curve** — Recall versus confidence; shows missed-object trade-off. |
| <img src="output/predictions/test_validation/confusion_matrix.png" width="550" alt="confusion_matrix"> | **confusion_matrix** — Detection confusion matrix including background; normalized version shows proportions. Its matching settings may differ from custom fixed-threshold metrics. |
| <img src="output/predictions/test_validation/confusion_matrix_normalized.png" width="550" alt="confusion_matrix_normalized"> | **confusion_matrix_normalized** — Detection confusion matrix including background; normalized version shows proportions. Its matching settings may differ from custom fixed-threshold metrics. |
| <img src="output/predictions/test_validation/val_batch0_labels.jpg" width="550" alt="val_batch0_labels"> | **val_batch0_labels** — Reference annotations for corresponding evaluation batch. |
| <img src="output/predictions/test_validation/val_batch0_pred.jpg" width="550" alt="val_batch0_pred"> | **val_batch0_pred** — Predicted boxes for qualitative localization and duplicate inspection. |
| <img src="output/predictions/test_validation/val_batch1_labels.jpg" width="550" alt="val_batch1_labels"> | **val_batch1_labels** — Reference annotations for corresponding evaluation batch. |
| <img src="output/predictions/test_validation/val_batch1_pred.jpg" width="550" alt="val_batch1_pred"> | **val_batch1_pred** — Predicted boxes for qualitative localization and duplicate inspection. |
| <img src="output/predictions/test_validation/val_batch2_labels.jpg" width="550" alt="val_batch2_labels"> | **val_batch2_labels** — Reference annotations for corresponding evaluation batch. |
| <img src="output/predictions/test_validation/val_batch2_pred.jpg" width="550" alt="val_batch2_pred"> | **val_batch2_pred** — Predicted boxes for qualitative localization and duplicate inspection. |

#### Per-image fixed-threshold evaluation

| Image | GT | Predictions | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| hamster104 | 1 | 2 | 1 | 1 | 0 |
| hamster12 | 1 | 3 | 0 | 3 | 1 |
| hamster131 | 1 | 2 | 1 | 1 | 0 |
| hamster159 | 1 | 3 | 1 | 2 | 0 |
| hamster180 | 1 | 4 | 1 | 3 | 0 |
| hamster207 | 1 | 0 | 0 | 0 | 1 |
| hamster214 | 1 | 2 | 1 | 1 | 0 |
| hamster223 | 1 | 1 | 0 | 1 | 1 |
| hamster242 | 1 | 1 | 1 | 0 | 0 |
| hamster24 | 1 | 5 | 1 | 4 | 0 |
| hamster30 | 1 | 1 | 1 | 0 | 0 |
| hamster53 | 1 | 1 | 1 | 0 | 0 |
| hamster62 | 1 | 1 | 1 | 0 | 0 |
| hamster67 | 1 | 1 | 1 | 0 | 0 |
| hamster71 | 1 | 1 | 1 | 0 | 0 |
| hamster73 | 1 | 7 | 1 | 6 | 0 |
| hamster91 | 1 | 0 | 0 | 0 | 1 |
| hamster98 | 1 | 0 | 0 | 0 | 1 |
| hamster99 | 1 | 2 | 1 | 1 | 0 |

Hamster73 alone contributes six false positives (26.1% of all FP); hamster24 contributes four. Hamster12 and hamster223 have detections but no qualified match. Hamster207, hamster91 and hamster98 have no retained predictions. Inspect these cases before changing thresholds. A higher confidence cutoff may reduce FP but can also lose TP. NMS IoU and evaluation IoU are different parameters.

## 3. Repository structure
```text
Exploring_YOLO-v8/
├── Exploration_YOLO_v8_Object_Detection_PyTorch_ver_04Dec2026.ipynb
├── README.md
├── requirements.txt
├── assets/01-Yolo-v8/
├── images/                         # optional COCO inputs
├── dataset/hamster/                # train, valid, test, YAML, attribution
├── output/                # archived figures, reports, checkpoints
└── output/                         # generated by future runs
```
## 4. Requirements and installation
Python 3.10+; CPU or CUDA-compatible PyTorch. Install a matching torch/torchvision pair using the [PyTorch selector](https://pytorch.org/get-started/locally/). Then:
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m jupyter lab
```
## 5. Execution
Local: launch Jupyter from the project root. Colab: upload ZIP to session storage, extract into `/content`, open the notebook and set PROJECT_ROOT to the extracted directory. Select GPU if available. Install dependencies as needed. Run all cells in order. Optional COCO inference skips cleanly if images/ is empty. Training downloads pretrained weights if needed. New outputs are written to output/; archived outputs remain unchanged. To preserve multiple new runs, rename output/ before rerunning.

## 6. Achievements and lessons learned
The two-epoch run demonstrates transfer learning and end-to-end detection evaluation. AP50 is encouraging for a smoke-test baseline, but fixed-threshold precision and stricter localization AP expose substantial improvement opportunities. Detection is not classification: one-to-one matching, false positives and missed objects matter. Confidence is not calibrated correctness.

## 7. Future work
| Experiment | Evaluation |
|---|---|
| Longer training and early stopping | Validation AP and loss |
| Freeze versus full adaptation | AP, time, trainable parameters |
| Confidence and NMS tuning | Validation precision/recall trade-off |
| Source-group split and negative scenes | Leakage audit, false positives |
| Larger independent test and multiple seeds | AP variability and uncertainty |
| YOLOv8n versus s and other detectors | AP, latency, memory under identical conditions |

## 8. References and provenance
- Redmon et al., [You Only Look Once](https://arxiv.org/abs/1506.02640), CVPR 2016.
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/), architecture and benchmarks.
- [Ultralytics detection metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/).
- Lin et al., [Microsoft COCO](https://arxiv.org/abs/1405.0312).
- [Hamster recognition dataset](https://universe.roboflow.com/-vftqe/hamster-recognition), supplied export declares CC BY 4.0; preserve dataset attribution and verify image rights.
- Supplied tutorial illustrations: original creator not identified; verify redistribution permission. Ultralytics software/checkpoints have their own licensing terms; review before publication.

**Author:** M. Ghazel. **Requested README version:** 29-Nov-2026. **Revision:** 04-Dec-2026. Archived run metadata reports 19-Nov-2026. No fresh training or inference was executed during this revision. Historical absolute paths remain in archived metadata for provenance; they are not runtime configuration.
