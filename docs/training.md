# Training XMNet

[Project overview](../README.md) · [Training script](../Train.py) · [Model](../backboneModels.py)

## Dataset layout

Download the dataset from the [shared folder](https://drive.google.com/drive/folders/10QKsb3v__qpHuMqM96EA40M_M2DeYXN3). Use label files and checkpoints only from sources you trust. Python can run code when it reads a pickle file such as `labels.pkl`.

Set `--data_dir` to the folder that contains your dataset. For example, `--data_dir ./data --dataset soybean_2_1` tells the script to look in `./data/soybean_2_1/`.

| Example path | Contents |
| --- | --- |
| `data/soybean_2_1/train/7.jpg` | Training image with ID 7 |
| `data/soybean_2_1/test/42.jpg` | Test image with ID 42 |
| `data/soybean_2_1/labels.pkl` | Look up each label by image ID. For example, `labels[7]` gives the class for image 7. Class numbers start at 1. |
| `data/soybean_2_1/l2_mask/7.png` | A single-channel mask the same size as image 7. Nonzero pixels mark veins. |

For segmentation or mask guidance, include a mask for each training and test image. The code crops and flips each image and its mask together. Keep all images of the same specimen in the same split.

## Training modes

Run these commands from the project folder. The first run downloads pretrained weights from torchvision unless you load a checkpoint or use `--no_pretrained`. Run `python Train.py --help` to see all options.

| Goal | Options |
| --- | --- |
| Train the classifier | `--xmnet --cls_included` |
| Train the decoder using a saved classifier | `--xmnet --seg_included --unet --freeze_all --model_path PATH` |
| Train both tasks together | `--xmnet --cls_included --seg_included --unet` |
| Compare mask-guided attention | `--xmnet --cls_included --maskguided` |
| Train without attention | `--cls_included` |

XMNet uses DenseNet-161 by default. You can also use DenseNet-121, ResNet-18, ResNet-34, ResNet-50 or MobileNet V2. If you load a classifier checkpoint, keep the same encoder and number of classes. For segmentation, use `--unet` for U-Net or leave it out for U-Net 3+.

### Try one epoch

This example uses small images and skips XGBoost so you can check your setup quickly.

```bash
python Train.py --xmnet --cls_included --data_dir ./data --dataset soybean_2_1 \
  --backbone_class mobilenet_v2 --seg_size 128 --batch_size 4 --max_epoch 1 \
  --no_pretrained --trials 0
```

The [shell script](../train_model_cls.sh) has three options for soybean classification. Use `1` for XMNet, `2` for mask guidance or `3` to train without attention. Then give the encoder name and data folder.

```bash
./train_model_cls.sh 1 densenet161 ./data --batch_size 4 --trials 0
```

## Default settings

| Setting | Default |
| --- | --- |
| Image crop | 448 × 448 pixels. Use a multiple of 32 for `--seg_size`. |
| Batch size | 32 images, or 8 when loading a checkpoint |
| Training length | 150 epochs |
| Optimizer | SGD with momentum 0.9 and weight decay 0.0005 |
| Learning rate | Starts at 0.05 and follows a cosine schedule |

The script uses CUDA when available. Use `--amp` for mixed precision or `--dataparallel` for multiple GPUs.

## Saved files

The script saves the weights with the lowest average training loss in `checkpoint/`. Loading a checkpoint restores the weights and starts a new optimizer and learning rate schedule.

Each run gets a folder under `results/<backbone>/<experiment>/<timestamp>/`.

| File | Contents |
| --- | --- |
| `config.json` | Settings for the run |
| `metrics.csv` | Loss and scores after each epoch. Accuracy and mean batch IoU range from 0 to 1. |
| `booster.json` | Trained XGBoost model, if enabled |
| `xgboost.json` | XGBoost settings, training loss and test accuracy, if enabled |

The decoder predicts a mask at half the input width and height.

## How XGBoost is evaluated

Include every class in the training set. The script loads the saved classifier and extracts image features once. By default, Optuna tries 150 combinations of learning rate and regularization settings. It chooses the combination with the lowest training log loss. For new experiments, use a separate validation set to check how well those settings work on unseen images.

The [original script](https://github.com/Ramy-Farag/xmnet/blob/3563a4e82dcf80f9d24b9622985e85267b989d6d/Train.py) used test scores to decide when to stop training XGBoost. The current script evaluates XGBoost on the test set once, after training. Results may differ from those in the [paper](https://doi.org/10.1109/IJCNN60899.2024.10651093).

## Docker

Build the image with the [Dockerfile](../Dockerfile) and run the CPU tests first. The last command trains on a GPU and requires the NVIDIA container runtime. It mounts the data as read-only and saves results on your computer.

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
