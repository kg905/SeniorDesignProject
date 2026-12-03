# Latest Fusion Geometry training dataset

**BabyTraining - Final2.zip** is the latest team-supplied dataset for NestWatch Fusion Geometry. [Download BabyTraining - Final2.zip from Google Drive](https://drive.google.com/file/d/1qISy8P0asBk7PupcepPy0leehDJy_mQE/view?usp=sharing). The linked archive passed the ZIP integrity check and contains 4,802 JPEGs under `BabyTraining - V1/`.

| Folder | Images |
| --- | ---: |
| Back | 1,652 |
| Prone | 1,617 |
| Side | 1,468 |
| Unknown | 65 |
| Total | 4,802 |

The team reviewed and filtered the images manually, then sorted clear body positions into `back`, `side`, and `prone`. Images with an unclear position went into `unknown`. Colab uses these folder names as posture labels, checks that images decode, and reports duplicate groups and conflicting labels. The table shows the original archive counts. The import summary reports the unique images eligible for training after exclusions, including the exclusion of `unknown` from posture training.

The ZIP’s SHA-256 is `ad1e56dd67a9e19987c8b4520c689c6f30a0c85a1708ab4ed625a80eee92e3e6`. Colab prints the counts it imports.

1. Open [Fusion Geometry in Google Colab](https://colab.research.google.com/github/kg905/SeniorDesignProject/blob/main/notebooks/fusion_geometry_colab.ipynb).
2. In section 3, select `BabyTraining - Final2.zip` from your computer or set `ZIP_IN_DRIVE = '/content/drive/MyDrive/BabyTraining - Final2.zip'` and adjust the folder if needed.
3. In section 4, check the detected folders and counts. The importer expects `back`, `side`, and `prone` posture folders and accepts an optional `unknown` folder. It can find the posture folders inside a single enclosing directory.

The Raspberry Pis use the exported model and runtime. See the [latest model and evaluation](../../latest-model/fusion-geometry-2/README.md) and the [device quickstart](../../docs/PI_FUSION_QUICKSTART.md).
