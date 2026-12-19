# XMNet

**IEEE IJCNN 2024** &nbsp; · &nbsp; [Paper](https://doi.org/10.1109/IJCNN60899.2024.10651093) &nbsp; · &nbsp; [Dataset](https://drive.google.com/drive/folders/10QKsb3v__qpHuMqM96EA40M_M2DeYXN3) &nbsp; · &nbsp; [Training guide](docs/training.md) &nbsp; · &nbsp; [Citation](#citation)

Two cultivars can have nearly identical leaf outlines. **XMNet** learns which fine details distinguish them and traces their vein networks with a shared image encoder. The classifier learns spatial attention from image features alone. A separate decoder uses features at multiple scales to predict the vein mask.

![A shared encoder processes a leaf image. Pooled, attention-weighted features feed XGBoost for classification, while a decoder predicts a vein mask.](docs/pipeline.svg)

## How it works

- **Spatial attention** combines the channel mean and maximum with a learned 1 × 1 convolution. The network blends the weighted and original features equally.
- **Classification** trains a linear head on pooled features. An optional second stage fits a linear XGBoost classifier with Optuna.
- **Segmentation** uses skip connections from five encoder stages. Train the decoder from a classification checkpoint or optimize both tasks together.

The default classification path needs only images and class labels. Vein masks are required for segmentation and the optional mask-guided comparison.

## Quick start

Use Python 3.12 in a fresh environment. These commands use a POSIX shell.

```bash
git clone https://github.com/Ramy-Farag/xmnet.git
cd xmnet
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [CPU tests](tests/test_xmnet.py) exercise the DenseNet-161 classifier, image and mask loading, and transfer to both decoders using synthetic data. They run without dataset or pretrained weight downloads.

## Train on soybean leaves

Follow the [dataset layout](docs/training.md#dataset-layout) to prepare `data/soybean_2_1/`. Start with the classifier and use the checkpoint path printed at the end of training for the decoder.

**1. Train the classifier and fit XGBoost**

```bash
python Train.py --xmnet --cls_included --backbone_class densenet161 \
  --data_dir ./data --dataset soybean_2_1 --num_classes 200
```

**2. Train the U-Net decoder with the encoder frozen**

Replace the example path with the saved classification checkpoint.

```bash
python Train.py --xmnet --seg_included --unet --freeze_all \
  --backbone_class densenet161 --data_dir ./data --dataset soybean_2_1 \
  --num_classes 200 --model_path ./checkpoint/your_classifier.pth
```

Use `--trials 0` to skip XGBoost or `--batch_size 2` to reduce memory use. See the [training guide](docs/training.md) for joint training, comparison runs, Docker and output files.

## Code

| File | Purpose |
| --- | --- |
| [Train.py](Train.py) | Training, checkpoint transfer, evaluation and XGBoost fitting |
| [backboneModels.py](backboneModels.py) | Encoders, attention and pooled feature extraction |
| [unet3.py](unet3.py) | U-Net and U-Net 3+ decoders |
| [leafvein2.py](leafvein2.py) | Paired image and mask transforms |

## Citation

If you use XMNet in your research, please cite the [IJCNN paper](https://doi.org/10.1109/IJCNN60899.2024.10651093). GitHub also reads [CITATION.cff](CITATION.cff).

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

This implementation builds on [MGANet](https://github.com/Markin-Wang/MGANet). The [earlier code snapshot](https://github.com/Ramy-Farag/xmnet/tree/3563a4e82dcf80f9d24b9622985e85267b989d6d) preserves the original experiment scripts.
