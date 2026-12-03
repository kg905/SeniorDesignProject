# NestWatch

NestWatch is our senior design research prototype for monitoring posture and position. We built it as a two-part system so the camera can stay at the crib while a separate alarm can be placed nearby.

- **Smart crib camera (Raspberry Pi 5).** The camera captures frames and runs our posture model locally. The Pi 5 applies the posture alert rules and sends the resulting alarm state over our private network.
- **Portable alarm (Raspberry Pi 4).** The alarm receives that state and operates a buzzer. Image processing and posture prediction run on the crib camera.

We developed **Fusion Geometry**, a custom machine learning model built as a two-branch neural network. The **image branch** uses MobileNetV3 Small to learn visual features from the frame. The **metrics branch** learns from 12 measurements derived from landmarks, including shoulder and hip widths and angles. A final classifier combines the two branches’ features to score three postures: **back, side, and prone**. It assigns the highest-scoring posture when the frame has sufficient body evidence and the score reaches 50%. Otherwise, it returns `unknown`. [How the model assigns and evaluates posture](#evaluation-and-the-95-goal)

Do not rely on this research prototype for infant supervision.

## Latest Fusion Geometry model and dataset

| Item | File and access |
| --- | --- |
| Latest model | [Fusion Geometry 2 evaluation and checksums](latest-model/fusion-geometry-2/README.md) · [Download the NestWatch deployment ZIP](https://media.githubusercontent.com/media/kg905/SeniorDesignProject/main/latest-model/fusion-geometry-2/NestWatch_Pi5_Fusion_Geometry2.zip) |
| Latest training dataset | [BabyTraining - Final2.zip](data/team_datasets/README.md) · 4,802 images in the linked archive · [Download from Google Drive](https://drive.google.com/file/d/1qISy8P0asBk7PupcepPy0leehDJy_mQE/view?usp=sharing) |
| Training notebook | [Open Fusion Geometry in Google Colab](https://colab.research.google.com/github/kg905/SeniorDesignProject/blob/main/notebooks/fusion_geometry_colab.ipynb) |
| Device setup | [Pi 5 camera and Pi 4 alarm quickstart](docs/PI_FUSION_QUICKSTART.md) |

## Model results over time

The latest team upload, **Fusion Geometry 2**, achieved **76.1% accuracy** and **0.756 macro F1** on the 565 test images it assigned to back, side, or prone, for **64.6% coverage** across 875 test images.

| Model | Full test cohort | Coverage | Accuracy on assigned postures | Macro F1 on assigned postures |
| --- | --- | ---: | ---: | ---: |
| [12-metric baseline](past-models/baselines/posture_baseline_v2/test.json) | Roboflow · 885 | 32.3% | 58.0% | 0.546 |
| [Image + metrics baseline](past-models/baselines/image_research_final/test.json) | Roboflow · 885 | 52.1% | 65.1% | 0.643 |
| [MediaPipe baseline](past-models/hybrid-alternative-v1/baseline-model/test.json) | Roboflow · 882 | 39.3% | 59.7% | 0.552 |
| [MediaPipe + YOLO hybrid](past-models/hybrid-alternative-v1/hybrid-model/test.json) | Roboflow · 882 | 49.8% | 58.5% | 0.562 |
| [Team Colab hybrid](past-models/team-runs/colab-31p5-4094df16/test.json) | Team · 267 | 51.3% | 61.3% | 0.557 |
| [Directed metrics](past-models/fusion-geometry-v2/directed_metrics_model/test.json) | Roboflow · 882 | 51.9% | 66.6% | 0.643 |
| [Image + geometry fusion](past-models/fusion-geometry-v2/model/test.json) | Roboflow · 882 | 66.9% | 72.4% | 0.707 |
| [Image + directed geometry fusion](past-models/fusion-geometry-v2/directed_fusion_model/test.json) | Roboflow · 882 | 68.5% | 73.2% | 0.724 |
| [Previous team fusion](past-models/team-runs/fusion-49p2-98dbc3ec/test.json) | Team · 512 | 68.0% | 72.4% | 0.716 |
| **[Latest team Fusion Geometry 2](latest-model/fusion-geometry-2/test.json)** | **Team · 875** | **64.6%** | **76.1%** | **0.756** |

Coverage is the percentage of the full test cohort assigned back, side, or prone. Accuracy and macro F1 use only those assigned images. Macro F1 gives back, side, and prone equal weight and is recalculated from each report after excluding predictions of `unknown`. The cohort column identifies the full test set. Models may assign postures to different subsets even within the same test set. The linked reports retain the assignment counts and full-test results for evaluating abstentions.

## Datasets and original sources

| Dataset | Images and use | Original source | Export or archive |
| --- | --- | --- | --- |
| BabyTraining - Final2 | 4,802 JPEGs manually reviewed and sorted into back, side, prone, and unknown. Latest team dataset for the Fusion Geometry Colab. | Team-provided [Google Drive archive](https://drive.google.com/file/d/1qISy8P0asBk7PupcepPy0leehDJy_mQE/view?usp=sharing) | [Folder counts, checksum, and Colab usage](data/team_datasets/README.md) |
| baby-detection v16 | 4,814 publisher-labeled images with posture boxes. Source for the original Roboflow posture evaluations. | [Roboflow Universe](https://universe.roboflow.com/dorsaf-0k2mw/baby-detection-zp6c1) · [CC BY 4.0 export attribution](data/datasets/posture/README.dataset.txt) | [Original COCO ZIP](https://media.githubusercontent.com/media/kg905/SeniorDesignProject/main/data/uploads/baby-detection.v16i.coco.zip) |
| baby v5 dataset70_20_10 | 1,000 baby/face-box images used for dataset intake and review. These images lack publisher posture labels. | [Roboflow Universe](https://universe.roboflow.com/dat-1yih3/baby-z5nw7) · [Public Domain export attribution](data/datasets/baby_face/README.dataset.txt) | [Original COCO ZIP](https://media.githubusercontent.com/media/kg905/SeniorDesignProject/main/data/uploads/baby.v5-dataset70_20_10.coco.zip) |

### How we prepared BabyTraining - Final2.zip

We manually reviewed and filtered the images by visible body position. We placed clear views into `back/` (lying on the back), `side/` (lying on either side), or `prone/` (lying on the belly). We placed images in `unknown/` when we could not confidently determine the position, for example because the body was obscured or the angle was ambiguous. We packaged the four folders together under `BabyTraining - V1/` in the final ZIP.

Colab reads the folder names as our labels and writes an image manifest. During import it checks that images decode, groups duplicate or related images to support grouped splits, and excludes conflicting labels from training. The ZIP contains **1,652 back**, **1,468 side**, **1,617 prone**, and **65 unknown** images. These are archive counts. Colab reports separate counts for unique training-eligible images after its checks. The 65 unknown images stay in the archive for review and are excluded from posture training. [Dataset layout and Colab usage](data/team_datasets/README.md)

## Past Models

Explore [Past Models](past-models/README.md) for earlier fusion and hybrid packages, baseline evaluations, Colab notebooks, and workflow documents.

## How the models evolved

The original metrics-only workflow used MediaPipe face and pose landmarks to extract 12 measurements, then trained a posture classifier on reviewed labels. An image-plus-metrics baseline added a MobileNetV3 image representation. The YOLO + MediaPipe experiment added body localization and keypoint recovery, while keeping a single final posture classifier. The team Colab hybrid used a separate test cohort and has its own preserved deployment package. [Baseline study](past-models/baselines/DATASET_RESULTS.md) · [Hybrid workflow](past-models/workflows/HYBRID_ALTERNATIVE.md) · [Team package history](past-models/workflows/TEAM_TEST_RUNS.md)

Fusion Geometry combines a visual encoder with the 12 explicit measurements, missing-value indicators, and a pose-quality flag. Its directed geometry preserves information the old shoulder and hip line angles could discard. YOLO can recover 2D keypoints, while MediaPipe supplies face and depth observations when available. A detection failure or multiple detected people or faces can leave a frame unknown. The display draws the observed joints, vectors, and angles for the classified frame and shows the posture scores and alarm state. [Fusion Geometry workflow and examples](docs/FUSION_GEOMETRY_V2.md)

## Train and export in Colab

1. Open the [Fusion Geometry Colab](https://colab.research.google.com/github/kg905/SeniorDesignProject/blob/main/notebooks/fusion_geometry_colab.ipynb) and select a GPU runtime for training.
2. In section 3, upload **BabyTraining - Final2.zip** or select it from Drive using `ZIP_IN_DRIVE`. Section 4 checks the folder layout and counts. Back, side, and prone are training classes. The unknown folder is excluded from posture training. [Dataset instructions](data/team_datasets/README.md)
3. Extract features and train in sections 5–6. Image and metric processing are fitted on training groups. Validation chooses the training checkpoint, calibration, and acceptance threshold. Section 6A reports the held-out evaluation, including assigned-only accuracy and F1.
4. Inspect example scans and export the matching Pi runtime in section 8. Save the deployment ZIP and reports before resetting Colab. Use the model, feature metadata, detector assets, and runtime from the same export. [Pi 5 and Pi 4 quickstart](docs/PI_FUSION_QUICKSTART.md)

Earlier workflows remain available for [label-first review](past-models/workflows/TRAIN_AND_SHOWCASE.md), [manual folder sorting](past-models/workflows/MANUAL_FOLDERS.md), [classifier improvement](past-models/workflows/IMPROVE_MODEL.md), and [baseline reproduction in Colab](past-models/notebooks/colab.ipynb). The baseline reproduction notebook takes the [NestWatch source ZIP](https://media.githubusercontent.com/media/kg905/SeniorDesignProject/main/past-models/baselines/nestwatch-source.zip) and runs on a CPU runtime.

## Dataset intake and labeling

The completed uploaded-data run reconstructed both exports from all 12 attachments, audited 5,814 images, extracted the requested features, trained metrics-only and image+metric baselines, and generated a review queue. The 4,814-image export already has posture labels; the 1,000-image export labels baby/face boxes only. Publisher labels remain distinct from independent human verification. Archived results are in `past-models/baselines/posture_baseline_v2`, `past-models/baselines/image_research_final`, and `past-models/baselines/dataset_audit_v2`.

To reproduce the exploratory workflow after extracting the original exports:

```bash
nestwatch audit-coco --dataset posture=/path/to/posture-export --dataset baby_face=/path/to/baby-face-export --output artifacts/new-audit
nestwatch extract artifacts/new-audit/images.csv --output artifacts/new-audit/features.csv --workers 2
nestwatch train artifacts/new-audit/features.csv --exploratory --output artifacts/new-metrics-run
nestwatch embed artifacts/new-audit/features.csv --output artifacts/new-audit/embeddings.npz
nestwatch train-image artifacts/new-audit/features.csv --embeddings artifacts/new-audit/embeddings.npz --output artifacts/new-image-run
nestwatch propose-unlabeled artifacts/new-audit/features.csv --embeddings artifacts/new-audit/embeddings.npz --classifier artifacts/new-image-run/posture.joblib --output artifacts/new-audit/review_queue.csv
```

This mode separates conservative source/duplicate groups, not individual babies. It quarantines contradictory labels on declared same-source images; near-duplicate frames showing posture changes are only grouped. Unknown-image suggestions never become ground truth. Standard training without `--exploratory` still requires reviewed labels and actual baby/session IDs. Do not invent IDs to bypass that requirement. Use `analyze-video --allow-exploratory` only for offline research; no corresponding bypass exists for live monitoring.

The original COCO exports were reconstructed from verified upload parts. The intake audit recorded 47 exact duplicate files and quarantined contradictory posture labels on declared same-source images. Source grouping also keeps near-duplicates together. See the [original dataset audit](past-models/baselines/DATASET_RESULTS.md) and the [archive reconstruction instructions](past-models/project-history.md#dataset-intake-and-labeling).

```bash
nestwatch manifest /path/to/exported/images --output data/manifest.csv
```

This indexes images recursively, verifies image decoding, removes exact-byte duplicates, and leaves posture **unknown/unreviewed**. It does not guess labels from dataset titles or file paths. Original images are never moved. The manifest is the logical split; training later writes a split manifest rather than copying private images into extra folders.

In a notebook:

```python
from nestwatch.data import review_widget
review_widget('data/manifest.csv', batch_size=12)
```

Review the visible body position and label each image as `back`, `side`, `prone`, or `unknown`. Use `unknown` for ambiguous postures, multiple people, or insufficient view. Base the label on the visible body position.

Provide a **real baby ID** shared across every recording of that same child, and a session ID for a recording/capture session. These identifiers come from authorized source metadata or known recordings, not face recognition, posture classes, filenames, or dataset names. Public datasets without identity metadata cannot establish baby-independent performance. Adjacent frames and augmentations must keep the same baby ID. Exact hashes catch only exact copies: inspect near-duplicates and overlapping sources too.

For labeling assistance, review a seed with at least three usable examples of every posture, extract features, and generate proposals:

```bash
nestwatch extract data/manifest.csv --output data/seed_features.csv
nestwatch suggest data/seed_features.csv --output data/suggested.csv
```

Then `review_widget('data/suggested.csv')` groups proposed postures for visual review. Predictions do **not** become ground truth: all proposed labels remain unreviewed and posture stays unknown until a person reviews them. This reduces organization work but cannot remove the need for trustworthy labels. Make test-set annotations independently/blinded to suggestions before freezing the final evaluation; otherwise the test labels can inherit the model's mistakes. Review disagreement with a second reviewer. Once labels are complete, the reviewed features CSV can go directly to `train`.

For a fully reviewed image manifest:

```bash
nestwatch extract data/manifest.csv --output data/features.csv
nestwatch train data/features.csv --output artifacts/run1
```

## Metric definitions

The baseline measurement contract below is feature schema 2. All geometry uses **pixel coordinates of the processed image**. Feature schema 2 stretches RGB input to **640x640**, matching the supplied posture export; this can distort the source's physical aspect ratio and is not a calibration. The projected torso scale is the distance between shoulder midpoint and hip midpoint. Detection failures produce missing measurements and an unknown observation, not a reassuring zero. Keep camera orientation, crop and preprocessing consistent. Older schema-1 artifacts are rejected.

| Metric | Implementation and interpretation |
| --- | --- |
| `shoulder_vec_mag` | Shoulder width / projected torso length; dimensionless, not centimeters |
| `hip_vec_mag` | Hip width / projected torso length |
| `shoulder_angle_deg` | Undirected shoulder-line angle in image coordinates, in `[-90,90)` |
| `hip_angle_deg` | Same for hips; positive image y points down |
| `shoulder_hip_angle_diff` | Smallest axial angle difference, `0–90` degrees |
| Four `*_visibility` metrics | MediaPipe estimates for landmarks 11, 12, 23, 24; not calibrated infant probabilities |
| `face_detected` | One face landmark result in the frame; false means not detected, not necessarily face down |
| `face_landmark_count` | Usually 478 when detected; count is largely fixed by the model and is not a face-visibility percentage |
| `head_lift_ratio` | `(mid_shoulder_z - nose_z) / world_torso_length`, only with a detected face and visible pose nose; otherwise missing. An estimated relative head position in camera depth. |

The model uses these 12 features in a class-balanced random forest. It learns multivariate posture boundaries from the reviewed training set. There are **no universal safe/unsafe ranges** supplied. Training writes per-class 5th/50th/95th feature percentiles for exploration; those are descriptive, not medical thresholds.

The heuristic landmark-quality threshold (0.5), minimum projected torso size (2% of image extent), model abstention score, and alarm delays are engineering choices. They are not clinically derived ranges. Pose landmarks are required in frame, with all four torso landmarks meeting visibility/presence thresholds. Multiple detected people/faces, poor landmarks, and low classifier scores yield `unknown`. Failure to detect a second person remains possible. Use a fixed single-crib view.

General-purpose MediaPipe models were not validated here on infants. These twelve features may be insufficient to distinguish supine from prone or recognize a face pressed into bedding. If held-out results are poor, collect suitable infant keypoint/posture annotations and evaluate a fine-tuned image/keypoint model, additional viewpoints, and camera calibration in a separate model-development iteration. Do not compensate by inventing reassuring cutoffs.

In Fusion Geometry, schema 3 keeps the same named inputs but measures shoulder and hip orientation relative to the torso vector, using the anatomical left-to-right direction. It uses a circular difference for the two angles. It requires fresh feature extraction and training. See the [geometry definitions and capture examples](docs/FUSION_GEOMETRY_V2.md).

## Evaluation and the 95% goal

**95% posture-classification accuracy was the project goal.** The team worked toward it by improving landmark recovery and combining visual appearance with measured body geometry. The latest Fusion Geometry 2 run fell short of that goal. Progress toward 95% is measured across the full labeled test set, including images the model leaves unassigned.

### How Fusion Geometry 2 assigns a posture

1. **Find body evidence.** MediaPipe locates shoulder, hip, and facial landmarks. When torso landmarks are unreliable, the packaged fallback uses YOLOv8 to locate the body, retries MediaPipe on the crop, and can use YOLO keypoints for recovery. If the body-evidence check fails, the frame is marked `unknown`.
2. **Combine appearance and geometry.** MobileNetV3 Small encodes the photo into 576 visual features. A second branch encodes the 12 posture measurements, their missing-value indicators, and pose quality into 64 learned features. The fusion network combines the two branches and produces one score each for **back**, **side**, and **prone**.
3. **Apply the 50% confidence rule.** As specified in the team's model discussion, the highest-scoring posture is assigned only when its score is **at least 0.50 (50%)** and the frame has passed the body-evidence check. For example, scores of 52% back, 30% side, and 18% prone yield **back**. Scores of 46%, 34%, and 20% yield **unknown**. The packaged model stores this cutoff as `score_threshold`. [Saved model configuration](latest-model/fusion-geometry-2/fusion.json) · [Inference code](src/nestwatch/fusion.py)

### How posture was evaluated

Each prediction was compared with the reference posture label on a held-out image. The report's confusion matrix records correct predictions, mix-ups between back, side, and prone, and `unknown` outputs for each reference posture. The latest report covers **875 images from 335 source groups**. Source groups account for related images and do not establish performance on previously unseen infants. [Test report and confusion matrix](latest-model/fusion-geometry-2/test.json)

- **Full-test accuracy for the project goal** was **49.1%** (430 correct out of 875). An `unknown` counts as an error for this measure.
- **Coverage** was **64.6%** (565 of 875 images received a posture). The other 310 were marked `unknown`.
- **On assigned postures**, accuracy was **76.1%** (430 correct out of 565) and **macro F1 was 0.756**, giving equal weight to back, side, and prone. [Evaluation and metric calculations](latest-model/fusion-geometry-2/README.md)

The 50% cutoff applies to a single image. The 95% goal applies to aggregate test performance. The still-image evaluation measures posture classification. Continuous posture monitoring would require a separate evaluation on annotated recordings. See [baseline evaluation details](past-models/project-history.md#evaluation-and-the-95-goal) for the earlier metrics-only experiments.

## Video and alarm behavior

In the current Fusion Geometry deployment, the Raspberry Pi 5 handles frame capture, feature extraction, classification, and alarm policy. The Pi 4 receives authenticated state over TCP port 5000 on the private network and operates the alarm. It does not need the training images or vision libraries. Use the scripts and detector assets from the same deployment ZIP. [Current Pi setup and device commands](docs/PI_FUSION_QUICKSTART.md)

### Baseline CLI and alarm policy

```bash
nestwatch analyze-video recording.mp4 --classifier artifacts/run1/posture.joblib \
  --output artifacts/recording.jsonl --fps 5
```

This processes video frames using **video time**, emits metrics/postures/state transitions, and never contacts the physical alarm. Outputs contain metadata only; raw video is not saved by the program. A file stream is unsuitable as a live camera watchdog; use `analyze-video` for Colab testing.

Live policy defaults:

- Continuous prone evidence for 1 second or side evidence for 2 seconds latches a `check_baby` alarm. Switching between side and prone does not erase accumulated concerning evidence.
- Continuous unknown evidence for 2 seconds triggers `monitor_fault`. An observation gap over 1.5 seconds immediately invalidates continuity and reports a fault. Missing data never establishes a back posture.
- A latched baby alert remains until stable back observations for 3 seconds **and** an explicit operator acknowledgement. Create the `--ack-file` on the Pi 5; an early acknowledgement is consumed without clearing the alert.

All delays require engineering and application-specific evaluation. The policy uses a monotonic clock and seconds, not frame counts. No automatic play/sleep inference or automatic face-visible alarm suppression is implemented.

```bash
# Pi 5, after actual training and hardware setup:
nestwatch monitor --picamera --classifier artifacts/run1/posture.joblib \
  --alarm-url http://192.168.50.1:8765 --ack-file /tmp/nestwatch-ack
# Explicit operator acknowledgement, after inspecting the situation:
touch /tmp/nestwatch-ack
```

For a USB camera omit `--picamera` and use `--source 0`. The live stream uses the latest captured frame, checks capture age, and rejects inference results older than 1.5 seconds. `--fps 5` is a request, not a guaranteed Pi frame rate. Measure actual latency/thermal behavior on your device. A solid-color image, camera obstruction, or changed viewpoint is not always detectable; this is another validation requirement.

See [deploy/raspberry-pi.md](deploy/raspberry-pi.md) for the private network, camera, GPIO, keys, services, and hardware checks.

## Local development

Python 3.11–3.13, 64-bit Linux. Raspberry Pi OS Bookworm (Python 3.11) or Trixie (Python 3.13) is the deployment target. Use the same package versions for training and inference. GPU acceleration is not required.

Install Git LFS to retrieve the model assets and original exports.

```bash
git lfs install
git clone https://github.com/kg905/SeniorDesignProject.git
cd SeniorDesignProject
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[vision,notebook,test]'
nestwatch download-models
python -m pytest -q
```

Linux needs `libgles2`, `libegl1`, `libgl1`, and `libportaudio2` for the MediaPipe/OpenCV imports, even with CPU inference. On Debian/Ubuntu install OS packages using your normal package manager. In the provided cloud workspace use `bash deploy/setup-cloud.sh`, then `source deploy/activate-cloud.sh`. The cloud helper installs the missing GLES library under `/workspace/nestwatch-runtime` using signed Debian indexes and verified packages, with no privileged writes. Model files are downloaded over verified HTTPS from versioned official Google objects and checked against pinned SHA256 hashes.

## Verification status

See [past-models/baselines/VALIDATION.md](past-models/baselines/VALIDATION.md) for checks performed in the cloud and [past-models/baselines/DATASET_RESULTS.md](past-models/baselines/DATASET_RESULTS.md) for real uploaded-image metrics and exploratory posture results. Synthetic tests verify software behavior only. Independent unseen-baby accuracy, actual Pi hardware performance, continuous infant event detection and clinical outcomes remain unvalidated.
