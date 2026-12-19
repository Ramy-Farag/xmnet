# Training XMNet

[Project overview](../README.md) · [Training script](../Train.py) · [Model](../backboneModels.py)

## Dataset layout

Download the data from the [shared folder](https://drive.google.com/drive/folders/10QKsb3v__qpHuMqM96EA40M_M2DeYXN3) if you have access. Only load trusted label files and checkpoints. The original label format uses Python pickle, which can execute code when opened.

`--data_dir` points to the parent of the dataset folder. The example below uses `--data_dir ./data --dataset soybean_2_1`.

| Example path | Contents |
| --- | --- |
| `data/soybean_2_1/train/7.jpg` | Training image with integer ID 7 |
| `data/soybean_2_1/test/42.jpg` | Test image with integer ID 42 |
| `data/soybean_2_1/labels.pkl` | A mapping or sequence indexed by integer image ID. Class labels begin at 1. |
| `data/soybean_2_1/l2_mask/7.png` | Single-channel mask matching the dimensions of image 7. Nonzero pixels mark veins. |

For segmentation or mask guidance, provide one mask for every training and test image. Keep each specimen in a single split. The loader applies the same crop and flip to the paired image and mask.

## Training modes

Run the commands from the repository root. The first run downloads torchvision weights unless you supply a checkpoint or pass `--no_pretrained`. Use `python Train.py --help` to list all options.

| Goal | Options |
| --- | --- |
| Train the classification head | `--xmnet --cls_included` |
| Fine-tune a decoder | `--xmnet --seg_included --unet --freeze_all --model_path PATH` |
| Train both heads together | `--xmnet --cls_included --seg_included --unet` |
| Compare mask-guided attention | `--xmnet --cls_included --maskguided` |
| Run the backbone baseline | `--cls_included` |

The default encoder is DenseNet-161. Other supported encoders are DenseNet-121, ResNet-18, ResNet-34, ResNet-50 and MobileNet V2. Use the same backbone and class count when transferring a classifier to the segmentation model. The decoder defaults to U-Net 3+ when `--unet` is omitted.

For a short check on prepared data, run one epoch with a smaller crop and skip the booster.

```bash
python Train.py --xmnet --cls_included --data_dir ./data --dataset soybean_2_1 \
  --backbone_class mobilenet_v2 --seg_size 128 --batch_size 4 --max_epoch 1 \
  --no_pretrained --trials 0
```

The [shell script](../train_model_cls.sh) offers soybean classification presets. Choose `1` for XMNet, `2` for mask guidance or `3` for the backbone baseline. The next arguments specify the encoder and data directory.

```bash
./train_model_cls.sh 1 densenet161 ./data --batch_size 4 --trials 0
```

## Settings and outputs

Training uses SGD with momentum 0.9, weight decay 0.0005 and cosine annealing over 150 epochs by default. The initial learning rate is 0.05. Crops default to 448 × 448. Use a multiple of 32 for `--seg_size`. Batch size defaults to 32 or 8 when starting from a checkpoint. CUDA is selected automatically when available. Pass `--amp` for mixed precision or `--dataparallel` for multiple GPUs.

- `checkpoint/` contains the weights with the lowest mean training loss for each run. Loading a checkpoint initializes weights and starts a new optimizer and schedule.
- `results/<backbone>/<experiment>/<timestamp>/` contains the configuration and per-epoch metrics. Accuracy and mean batch IoU are fractions. The decoder produces half-resolution mask logits.
- When classification and XGBoost are enabled, the same directory contains `booster.json` and `xgboost.json` with the selected parameters and final test accuracy.

### Interpretation

The current runner extracts pooled features once from the saved checkpoint. Optuna minimizes training log loss over 150 trials by default, tuning the linear booster's regularization and learning rate. All classes must be present in the training split. Training loss measures fit to the training set. Use a separate validation split for independent model selection in new experiments.

The [earlier script](https://github.com/Ramy-Farag/xmnet/blob/3563a4e82dcf80f9d24b9622985e85267b989d6d/Train.py) used the test split for booster early stopping. The current runner keeps test labels out of booster fitting and scores the selected booster once. These changes can affect results. Refer to the [paper](https://doi.org/10.1109/IJCNN60899.2024.10651093) for published comparisons.

## Docker

The [Dockerfile](../Dockerfile) packages the code and dependencies. Mount the dataset read-only and keep outputs on the host. For GPU training, use a CUDA-capable Docker host with the NVIDIA container runtime.

```bash
docker build -t xmnet .
docker run --rm xmnet python -m unittest discover -s tests -v
mkdir -p results checkpoint
docker run --rm --gpus all \
  -v "$PWD/data:/workspace/xmnet/data:ro" \
  -v "$PWD/results:/workspace/xmnet/results" \
  -v "$PWD/checkpoint:/workspace/xmnet/checkpoint" \
  xmnet python Train.py --xmnet --cls_included --batch_size 4
```
