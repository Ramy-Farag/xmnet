"""Offline CPU tests with random weights and synthetic inputs."""

import pickle
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from backboneModels import XMNET
from leafvein2 import Leafvein
from Train import build_model, parse_args, run_epoch


class XMNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(1)

    def test_default_encoder(self):
        model = XMNET("densenet161", num_classes=3, pretrained=False).eval()
        with torch.inference_mode():
            outputs, features = model(torch.rand(2, 3, 64, 64))
        self.assertEqual(outputs["out"].shape, (2, 3))
        self.assertEqual(features.shape, (2, 2208))

    def test_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(["--cls_included", "--data_dir", tmp])
            root = Path(tmp) / args.dataset
            (root / "train").mkdir(parents=True)
            (root / "labels.pkl").write_bytes(pickle.dumps({7: 2}))
            Image.new("RGB", (48, 48)).save(root / "train/7.jpg")
            image, label, _ = Leafvein(args, crop=[64, 64])[0]
            self.assertEqual(label, 1)
            self.assertEqual(image.shape, (3, 64, 64))
            (root / "l2_mask").mkdir()
            Image.new("L", (48, 48), 255).save(root / "l2_mask/7.png")
            args.seg_included = True
            _, _, mask = Leafvein(args, crop=[64, 64])[0]
            self.assertEqual(mask.sum().item(), 48 * 48)

    def test_transfer_to_decoders(self):
        flags = [
            "--xmnet",
            "--backbone_class",
            "mobilenet_v2",
            "--num_classes",
            "3",
            "--no_pretrained",
            "--seg_size",
            "64",
        ]
        model = build_model(parse_args([*flags, "--cls_included"]))
        batch = (torch.rand(2, 3, 64, 64), torch.tensor([1, 2]), torch.ones(2, 64, 64))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "classifier.pth"
            torch.save({"net": model.state_dict()}, path)
            for decoder in (["--unet"], []):
                with self.subTest(decoder=decoder):
                    args = parse_args(
                        [
                            *flags,
                            "--seg_included",
                            "--freeze_all",
                            "--model_path",
                            str(path),
                            *decoder,
                        ]
                    )
                    net = build_model(args)
                    self.assertFalse(
                        any(p.requires_grad for p in net.features.parameters())
                    )
                    optimizer = torch.optim.SGD(net.parameters(), lr=0.001)
                    scaler = torch.amp.GradScaler("cuda", enabled=False)
                    result = run_epoch(
                        net, [batch], args, torch.device("cpu"), optimizer, scaler
                    )
                    self.assertTrue(0 <= result["iou"] <= 1)
                    self.assertIsNotNone(next(net.decoder_layers.parameters()).grad)
                    with torch.inference_mode():
                        net.eval()
                        outputs, _ = net(batch[0])
                    self.assertEqual(outputs["Final_seg"].shape, (2, 1, 32, 32))
