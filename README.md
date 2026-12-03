# NestWatch

NestWatch is a senior design research prototype. The Raspberry Pi 5 camera estimates posture, and a Raspberry Pi 4 receives alarm events over the team's private network.

## Latest Fusion Geometry model and dataset

| Item | File and access |
| --- | --- |
| Latest model | [Fusion Geometry 2 evaluation and checksums](latest-model/fusion-geometry-2/README.md) · [Download the NestWatch deployment ZIP](https://media.githubusercontent.com/media/kg905/SeniorDesignProject/main/latest-model/fusion-geometry-2/NestWatch_Pi5_Fusion_Geometry2.zip) |
| Latest training dataset | [BabyTraining - Final2.zip](data/team_datasets/README.md) · 4,802 images in the linked archive · [Download from Google Drive](https://drive.google.com/file/d/1qISy8P0asBk7PupcepPy0leehDJy_mQE/view?usp=sharing) |
| Training notebook | [Open Fusion Geometry in Google Colab](https://colab.research.google.com/github/kg905/SeniorDesignProject/blob/main/notebooks/fusion_geometry_colab.ipynb) |
| Device setup | [Pi 5 camera and Pi 4 alarm quickstart](docs/PI_FUSION_QUICKSTART.md) |

The uploaded model's test report records 49.1% accuracy across 875 images and 76.1% accuracy on assigned postures at 64.6% coverage. NestWatch is a research prototype. It cannot measure breathing, oxygenation, or airway clearance. Do not rely on it for infant supervision.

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
