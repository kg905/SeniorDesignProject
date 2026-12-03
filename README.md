# NestWatch

NestWatch is a senior design research prototype. The Raspberry Pi 5 camera estimates posture, and a Raspberry Pi 4 receives alarm events over the team's private network.

## Latest Fusion Geometry model and dataset

| Item | File and access |
| --- | --- |
| Latest model | [Fusion Geometry 2 evaluation and checksums](latest-model/fusion-geometry-2/README.md) · [Download the NestWatch deployment ZIP](https://media.githubusercontent.com/media/kg905/SeniorDesignProject/main/latest-model/fusion-geometry-2/NestWatch_Pi5_Fusion_Geometry2.zip) |
| Latest training dataset | [BabyTraining - Final2.zip](data/team_datasets/README.md) · 4,802 images in the linked archive · [Download from Google Drive](https://drive.google.com/file/d/1qISy8P0asBk7PupcepPy0leehDJy_mQE/view?usp=sharing) |
| Training notebook | [Open Fusion Geometry in Google Colab](https://colab.research.google.com/github/kg905/SeniorDesignProject/blob/main/notebooks/fusion_geometry_colab.ipynb) |
| Device setup | [Pi 5 camera and Pi 4 alarm quickstart](docs/PI_FUSION_QUICKSTART.md) |

## Model results over time

On the same 882-image Roboflow test split, the path from MediaPipe alone to directed image-and-geometry fusion raised prediction coverage from **39.3% to 68.5%**, overall accuracy from **23.5% to 50.1%**, and macro F1 from **0.316 to 0.587**. The latest team upload, **Fusion Geometry 2**, achieved **64.6% coverage**, **49.1% overall accuracy**, and **0.592 macro F1** on its separate 875-image test set. Accuracy among its assigned predictions was **76.1%**.

| Model | Test cohort | Coverage | Overall accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| [12-metric baseline](past-models/baselines/posture_baseline_v2/test.json) | Roboflow · 885 | 32.3% | 18.8% | 0.272 |
| [Image + metrics baseline](past-models/baselines/image_research_final/test.json) | Roboflow · 885 | 52.1% | 33.9% | 0.443 |
| [MediaPipe baseline](past-models/hybrid-alternative-v1/baseline-model/test.json) | Roboflow · 882 | 39.3% | 23.5% | 0.316 |
| [MediaPipe + YOLO hybrid](past-models/hybrid-alternative-v1/hybrid-model/test.json) | Roboflow · 882 | 49.8% | 29.1% | 0.375 |
| [Team Colab hybrid](past-models/team-runs/colab-31p5-4094df16/test.json) | Team · 267 | 51.3% | 31.5% | 0.383 |
| [Directed metrics](past-models/fusion-geometry-v2/directed_metrics_model/test.json) | Roboflow · 882 | 51.9% | 34.6% | 0.440 |
| [Image + geometry fusion](past-models/fusion-geometry-v2/model/test.json) | Roboflow · 882 | 66.9% | 48.4% | 0.564 |
| [Image + directed geometry fusion](past-models/fusion-geometry-v2/directed_fusion_model/test.json) | Roboflow · 882 | 68.5% | 50.1% | 0.587 |
| [Previous team fusion](past-models/team-runs/fusion-49p2-98dbc3ec/test.json) | Team · 512 | 68.0% | 49.2% | 0.580 |
| **[Latest team Fusion Geometry 2](latest-model/fusion-geometry-2/test.json)** | **Team · 875** | **64.6%** | **49.1%** | **0.592** |

Coverage is the share of test images assigned a posture. Overall accuracy counts unknown predictions as errors. Macro F1 averages back, side, and prone F1 from the full-test confusion matrix. Compare scores directly within the same Roboflow split. Each team run used a separate test cohort.

NestWatch is a research prototype. It cannot measure breathing, oxygenation, or airway clearance. Do not rely on it for infant supervision.

## Datasets and original sources

| Dataset | Images and use | Original source | Export or archive |
| --- | --- | --- | --- |
| BabyTraining - Final2 | 4,802 JPEGs sorted into back, side, prone, and unknown. Latest team dataset for the Fusion Geometry Colab. | Team-provided [Google Drive archive](https://drive.google.com/file/d/1qISy8P0asBk7PupcepPy0leehDJy_mQE/view?usp=sharing) | [Folder counts, checksum, and Colab usage](data/team_datasets/README.md) |
| baby-detection v16 | 4,814 publisher-labeled images with posture boxes. Source for the original Roboflow posture evaluations. | [Roboflow Universe](https://universe.roboflow.com/dorsaf-0k2mw/baby-detection-zp6c1) · [CC BY 4.0 export attribution](data/datasets/posture/README.dataset.txt) | [Original COCO ZIP](https://media.githubusercontent.com/media/kg905/SeniorDesignProject/main/data/uploads/baby-detection.v16i.coco.zip) |
| baby v5 dataset70_20_10 | 1,000 baby/face-box images used for dataset intake and review. These images lack publisher posture labels. | [Roboflow Universe](https://universe.roboflow.com/dat-1yih3/baby-z5nw7) · [Public Domain export attribution](data/datasets/baby_face/README.dataset.txt) | [Original COCO ZIP](https://media.githubusercontent.com/media/kg905/SeniorDesignProject/main/data/uploads/baby.v5-dataset70_20_10.coco.zip) |

## Past Models

Explore [Past Models](past-models/README.md) for earlier fusion and hybrid packages, baseline evaluations, Colab notebooks, and workflow documents.

## Source and development

Use Git LFS to fetch model assets and ZIPs. See the [Fusion Geometry workflow](docs/FUSION_GEOMETRY_V2.md) for the feature schema, training process, and deployment details.

```bash
git lfs install
git clone https://github.com/kg905/SeniorDesignProject.git
cd SeniorDesignProject
git lfs pull
python -m pip install -e '.[vision,notebook,test]'
python -m pytest -q
```
