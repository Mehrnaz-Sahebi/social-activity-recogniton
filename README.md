# Vision-Based Recognition of Human Group Activities in Videos

This project recognizes what each person in a video is doing and what the group is doing as a whole. It also handles scenes with several social groups: it finds the groups and predicts an activity for each one.

The framework is **inspired by** [Ehsanpour et al. (ECCV 2020)](https://arxiv.org/abs/2007.02632). It is not the official implementation or an exact reproduction.

## Highlights

- Joint individual action and group activity recognition
- Social group discovery and per-group activity recognition
- I3D (ResNet-50) backbone pretrained on Kinetics-400, from PyTorchVideo
- RoIAlign person features, spatial self-attention and graph attention
- Support for the Collective Activity and Volleyball datasets
- Evaluation with ground-truth or detected person boxes

## Architecture

### Activity recognition

```mermaid
flowchart LR
    V[17-frame clip] --> B[I3D ResNet-50]
    B -->|Res4, middle frame| R[RoIAlign]
    X[Person boxes] --> R
    R --> SA[Self-attention] --> AP[Attention pooling] --> G[Graph attention]
    G --> I[Individual actions]
    G --> P[Pool over people]
    B -->|Res5| S[Average pooling + FC]
    P --> A((Add))
    S --> A
    A --> GA[Group activity]
```

1. Each clip has 17 frames (the annotated frame plus 8 before and 8 after), resized to 224 × 224.
2. RoIAlign extracts each person's features from the middle frame of the Res4 feature map.
3. Self-attention (1 head) relates spatial locations within each person, followed by attention pooling.
4. Graph attention (8 heads) models relations between people.
5. Pooled person features are added to the Res5 scene feature to classify the group activity.

The loss is the group cross-entropy plus λ times the sum of the individual cross-entropies.

### Social activity recognition

```mermaid
flowchart LR
    C[Clip] --> D[Person detector]
    D --> Z[Zone-based clustering]
    C --> F[I3D + person features]
    D --> F
    F --> G[Graph attention within each group]
    Z --> G
    G --> I[Individual actions]
    G --> P[Pool per group]
    F -->|Scene feature| A((Add))
    P --> A
    A --> O[Activity of each group]
```

The diagram shows inference from raw video. Training uses ground-truth boxes and groups. Graph edges connect only members of the same group, and each group is pooled and classified separately. At inference, groups come from Zone-Based DBSCAN or Zone-Based K-Means applied to the middle-frame boxes.

## Datasets

| Dataset | Split | Labels |
|---|---|---|
| [Collective Activity](https://cvgl.stanford.edu/projects/collective/collectiveActivity.html) | 32 train / 12 test sequences (44 total) | Crossing, waiting, queuing, walking, talking |
| [Volleyball](https://github.com/mostafa-saad/deep-activity-rec) | 3493 train / 1337 test clips (55 matches) | 8 group activities, 9 individual actions |
| [Social CAD](https://github.com/mahsaep/Social-human-activity-understanding-and-grouping) | Collective Activity sequences | Adds social groups and social activities |

For Collective Activity, frames containing a person with an undefined action are removed, which keeps 2274 of 2547 annotated frames. Datasets are not included in this repository; follow each dataset's terms of use.

## Installation

You need Python 3. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Training and evaluation were run on an NVIDIA Tesla T4 (16 GB).

## Usage

The scripts are configured through files rather than command-line arguments:

- `paths.py`: dataset, annotation and model paths
- `conf.py`: dataset, clip settings, architecture, run mode, box source and social group source

### 1. Prepare the data

| Dataset | Variables in `paths.py` |
|---|---|
| Collective Activity / Social CAD | `CAD_SEQUENCES_DIR`, `SOCIAL_CAD_ANNOTATIONS_DIR` |
| Volleyball | `VOLLEYBALL_SEQUENCES_DIR`, `VOLLEYBALL_ANNOTATIONS_DIR` |

### 2. Detect people

This is needed only for evaluation with detected boxes.

```bash
python3 detection/cad_make_annotations_with_detected_bb.py          # YOLOv11, COCO-pretrained
python3 detection/volleyball_make_annotations_with_detected_bb.py   # fine-tuned Faster R-CNN
```

To fine-tune Faster R-CNN on Volleyball first, run `python3 train_frcnn.py`. YOLO, Faster R-CNN and DETR can be compared with the other scripts in `detection/`.

The Collective Activity script uses `models/pretrained/yolov11m.pt`. The Volleyball script needs the fine-tuned Faster R-CNN checkpoint.

### 3. Train

Set `RUN_MODE = "train"` in `conf.py`, choose the dataset and architecture, then run one of:

```bash
python3 activity_recognition_pipeline.py   # individual and group activity
python3 social_recognition_pipeline.py     # social activity
```

Training uses Adam, dropout 0.5 and early stopping (patience 5).

| Setting | Learning rate | Batch size | λ |
|---|---:|---:|---:|
| Collective Activity | 1e-5 | 4 | 8 |
| Volleyball | 1e-4 | 3 | 8 |
| Social task | 1e-5 | 4 | 5 |

### 4. Evaluate

Set `RUN_MODE = "test"`, choose `BOUNDING_BOXES` (and `SOCIAL_GROUPS` for the social task), then run the same pipeline script.

The grouping methods are in `clustering/zone_based_dbscan.py` and `clustering/zone_based_kmeans.py`. They can be visualized with `visualizer_dbscan.py` and `visualizer_kmeans.py` in the same folder.

### 5. Visualize predictions

A trained checkpoint is not included, so train a model first. Then set the run ID in `conf.py` to that run and execute:

```bash
python3 visualize_results.py
```

It saves an image with the predictions drawn on it.

## Results

All values are percentages. GT means ground truth.

### Person detection

| Dataset | Detector | Precision | Recall | AP |
|---|---|---:|---:|---:|
| Collective Activity | YOLOv11 | 84.51 | 93.80 | 89.30 (AP@0.3) |
| Volleyball | Faster R-CNN, fine-tuned (confidence ≥ 0.15) | 88.55 | 96.56 | 97.60 (AP@0.5)* |

\*AP is computed over all confidence levels.

### Group activity accuracy

| Model | Collective, GT boxes | Collective, detected | Volleyball, GT boxes | Volleyball, detected |
|---|---:|---:|---:|---:|
| Baseline | 82.37 | 83.14 | 83.32 | 83.69 |
| + Self-attention | 84.84 | 84.28 | 85.71 | 85.49 |
| + Self-attention + GAT | **87.48** | **88.01** | **86.09** | **85.71** |

![Group activity accuracy with detected boxes](assets/group_activity_detected.png)

The full model gives the highest group activity accuracy in all four settings. To redraw the chart, install `matplotlib` and run `python3 scripts/plot_results.py`.

### Individual actions

Accuracy is reported for GT boxes and mAP for detected boxes.

| Model | Collective, GT | Collective, detected | Volleyball, GT | Volleyball, detected |
|---|---:|---:|---:|---:|
| Baseline | 69.16 | 53.76 | 77.47 | 37.53 |
| + Self-attention | 76.13 | 61.21 | 76.76 | **40.16** |
| + Self-attention + GAT | **80.32** | **73.56** | **78.03** | 34.91 |

On Volleyball with detected boxes, adding GAT lowers individual action mAP. The dataset's action classes are highly imbalanced.

### Social activity

| Grouping method | GT boxes, GT groups (acc.) | GT boxes, predicted groups (acc.) | Detected boxes, predicted groups (mAP) |
|---|---:|---:|---:|
| Zone-Based DBSCAN | 82.25 | **67.64** | 58.39 |
| Zone-Based K-Means | 82.25 | 66.86 | **61.60** |

## Project structure

```text
├── activity_recognition_pipeline.py   # individual and group activity
├── social_recognition_pipeline.py     # social activity
├── visualize_results.py               # draw predictions
├── train_frcnn.py                     # Faster R-CNN training
├── conf.py                            # experiment settings
├── paths.py                           # data and model paths
├── frcnn_dataset.py
├── social_cad_datahelper.py
├── social_cad_dataset.py
├── volleyball_datahepler.py
├── volleyball_dataset.py
├── requirements.txt
├── individual_activity_recognition/   # feature extractors, classifiers, models, GAT layers
├── detection/                         # YOLO, Faster R-CNN, DETR and box annotation
├── clustering/                        # zone-based grouping and its visualizers
├── models/                            # model weights
├── scripts/                           # result plots
└── assets/                            # figures
```

## Limitations and future work

- Volleyball individual actions are highly imbalanced; augmentation for rare classes could help.
- Grouping uses positions in a single frame, so it struggles in crowded scenes.
- Grouping cannot enforce the dataset's group size of one to four people.
- Other numbers of attention heads have not been tested.
- The framework could be evaluated on the richer JRDB-Social dataset.

## References

1. M. Ehsanpour, A. Abedin, F. Saleh, J. Shi, I. Reid, H. Rezatofighi. [Joint Learning of Social Groups, Individuals Action and Sub-group Activities in Videos](https://arxiv.org/abs/2007.02632). ECCV 2020. [Authors' code](https://github.com/mahsaep/Social-human-activity-understanding-and-grouping).
2. J. Carreira, A. Zisserman. Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset. CVPR 2017.
3. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.
4. W. Kay et al. The Kinetics Human Action Video Dataset. arXiv:1705.06950, 2017.
5. W. Choi, K. Shahid, S. Savarese. What Are They Doing?: Collective Activity Classification Using Spatio-Temporal Relationship Among People. ICCV Workshops, 2009.
6. M. S. Ibrahim, S. Muralidharan, Z. Deng, A. Vahdat, G. Mori. [A Hierarchical Deep Temporal Model for Group Activity Recognition](https://arxiv.org/abs/1511.06040). CVPR 2016.
7. A. Vaswani et al. Attention Is All You Need. NeurIPS 2017.
8. P. Veličković et al. Graph Attention Networks. arXiv:1710.10903.
9. S. Ren, K. He, R. Girshick, J. Sun. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. IEEE TPAMI, 2017.
10. M. Chen, S. Banitaan, M. Maleki. Enhancing Pedestrian Group Detection and Tracking Through Zone-Based Clustering. IEEE Access, 2023.
11. M. Ester, H.-P. Kriegel, J. Sander, X. Xu. A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise. KDD 1996.
12. J. MacQueen. Some Methods for Classification and Analysis of Multivariate Observations. 5th Berkeley Symposium, 1967.
13. S. Jahangard et al. JRDB-Social. CVPR 2024.
14. [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).

```bibtex
@inproceedings{ehsanpour2020joint,
  title     = {Joint Learning of Social Groups, Individuals Action and Sub-group Activities in Videos},
  author    = {Ehsanpour, Mahsa and Abedin, Alireza and Saleh, Fatemeh and Shi, Javen and Reid, Ian and Rezatofighi, Hamid},
  booktitle = {European Conference on Computer Vision (ECCV)},
  pages     = {177--195},
  year      = {2020}
}
```

## Acknowledgements

Developed by Mehrnaz Sahebi under the supervision of Dr. Mohammad Rahmati, Department of Computer Engineering, Amirkabir University of Technology (Tehran Polytechnic).