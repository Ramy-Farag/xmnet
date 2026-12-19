# XMNet

**IEEE IJCNN 2024** · [Paper](https://doi.org/10.1109/IJCNN60899.2024.10651093) · [Dataset](https://drive.google.com/drive/folders/10QKsb3v__qpHuMqM96EA40M_M2DeYXN3) · [Training guide](docs/training.md) · [Citation](#citation)

XMNet identifies plant varieties from leaf images and marks the veins in each image. Both tasks use the same image encoder.

![The encoder extracts features from a leaf image. XGBoost uses them to predict the variety, and a decoder maps the veins.](docs/pipeline.svg)

## How it works

- **Spatial attention** helps the model decide which parts of the image to focus on.
- **Classification** uses a linear classifier to predict the plant variety. You can also train XGBoost on the same features and use Optuna to tune it.
- **Segmentation** uses features from five stages of the encoder to mark vein pixels. You can train the decoder separately or train both tasks together.

For classification, you need images and class labels. For segmentation or mask-guided training, you also need a vein mask for each image.

## Quick start

Use Python 3.12. Run these commands in Bash.

```bash
git clone https://github.com/Ramy-Farag/xmnet.git
cd xmnet
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [CPU tests](tests/test_xmnet.py) check image and mask loading, the DenseNet-161 classifier and both decoders. They use generated images and run without a dataset or pretrained weights.

## Train on soybean leaves

Set up `data/soybean_2_1/` as shown in the [training guide](docs/training.md#dataset-layout).

### 1. Train the classifier and fit XGBoost

```bash
python Train.py --xmnet --cls_included --backbone_class densenet161 \
  --data_dir ./data --dataset soybean_2_1 --num_classes 200
```

### 2. Train the U-Net decoder

Replace `./checkpoint/your_classifier.pth` with the path printed in step 1. The `--freeze_all` flag keeps the encoder and classifier weights fixed while the decoder trains.

```bash
python Train.py --xmnet --seg_included --unet --freeze_all \
  --backbone_class densenet161 --data_dir ./data --dataset soybean_2_1 \
  --num_classes 200 --model_path ./checkpoint/your_classifier.pth
```

Use `--trials 0` to skip XGBoost or `--batch_size 2` to use less memory. The [training guide](docs/training.md) covers other training options, Docker and output files.

## Code

| File | Purpose |
| --- | --- |
| [Train.py](Train.py) | Trains and evaluates the models |
| [backboneModels.py](backboneModels.py) | Defines the encoders and attention layers |
| [unet3.py](unet3.py) | Defines the U-Net and U-Net 3+ decoders |
| [leafvein2.py](leafvein2.py) | Loads images and masks and applies the same crops and flips to both |

## Citation

If you use XMNet in your research, please cite the [IJCNN paper](https://doi.org/10.1109/IJCNN60899.2024.10651093). See [CITATION.cff](CITATION.cff) or copy the BibTeX below.

<details>
<summary>Copy BibTeX</summary>

```bibtex
@inproceedings{farag2024xmnet,
  author    = {Farag, Ramy and
               Demby's, Jacket and
               Arifuzzaman, Muhammad and
               DeSouza, Guilherme N.},
  title     = {{XMNet: XGBoost with Multitasking Network for Classification and Segmentation of Ultra-Fine-Grained Datasets}},
  booktitle = {2024 International Joint Conference on Neural Networks (IJCNN)},
  pages     = {1--6},
  year      = {2024},
  doi       = {10.1109/IJCNN60899.2024.10651093}
}
```

</details>

This code builds on [MGANet](https://github.com/Markin-Wang/MGANet). You can also view the [original training scripts](https://github.com/Ramy-Farag/xmnet/tree/3563a4e82dcf80f9d24b9622985e85267b989d6d).
