#!/usr/bin/env python3
import os
import sys
import glob
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import confusion_matrix

from Network.Network import ResNetCIFAR, ResNeXtCIFAR, DenseNetCIFAR, BaselineCNN

sys.dont_write_bytecode = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def SetupAll():
    ImageSize = [32, 32, 3]
    return ImageSize


def Accuracy(Pred, GT):
    return (np.sum(np.array(Pred) == np.array(GT)) * 100.0 / len(Pred))


def ConfusionMatrix(LabelsTrue, LabelsPred):
    LabelsTrue, LabelsPred = list(LabelsTrue), list(LabelsPred)
    cm = confusion_matrix(y_true=LabelsTrue, y_pred=LabelsPred)

    for i in range(10):
        print(str(cm[i, :]) + f" ({i})")
    class_numbers = [" ({0})".format(i) for i in range(10)]
    print("".join(class_numbers))
    print('Accuracy: ' + str(Accuracy(LabelsPred, LabelsTrue)) + '%')
    return cm


class CIFAR10FromPNG(Dataset):
    def __init__(self, img_paths, labels, transform=None):
        assert len(img_paths) == len(labels), f"{len(img_paths)} images vs {len(labels)} labels"
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(self.labels[idx])


def numeric_key(path: str) -> int:
    return int(os.path.splitext(os.path.basename(path))[0])


def load_labels(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".npy":
        return np.load(path).astype(int)

    if ext == ".json":
        with open(path, "r") as f:
            return np.array(json.load(f), dtype=int)

    if ext == ".txt":
        labels = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    labels.append(int(line))
        return np.array(labels, dtype=int)

    if ext == ".csv":
        import csv
        labels = []
        with open(path, "r") as f:
            reader = csv.reader(f)
            rows = list(reader)
        start = 0
        try:
            int(rows[0][-1])
        except:
            start = 1
        for r in rows[start:]:
            labels.append(int(r[-1]))
        return np.array(labels, dtype=int)

    raise ValueError(f"Unsupported label file type: {path}")


def build_model(model_type: str, num_classes: int = 10):
    model_type = model_type.lower()
    if model_type == "baseline":
        return BaselineCNN(num_classes=num_classes)
    if model_type == "resnet20":
        return ResNetCIFAR(layers=(3, 3, 3), num_classes=num_classes)
    if model_type == "resnet56":
        return ResNetCIFAR(layers=(9, 9, 9), num_classes=num_classes)
    if model_type == "resnext29":
        return ResNeXtCIFAR(layers=(3, 3, 3), num_classes=num_classes, cardinality=8, base_width=4)
    if model_type == "densenetbc100":
        return DenseNetCIFAR(num_classes=num_classes)
    if model_type == "densenet40":
        return DenseNetCIFAR(depth=40, growth_rate=12, init_channels=24, num_classes=num_classes)

    raise ValueError("Unknown --ModelType. Use: baseline, resnet20, resnet56, resnext29, densenetbc100, densenet40")


def save_confusion_matrix(cm, out_path, title):
    plt.figure(figsize=(6, 6))
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def TestOperation(ImageSize, ModelPath, TestSet, LabelsPathPred, ModelType):
    model = build_model(ModelType, num_classes=10).to(device)
    ckpt = torch.load(ModelPath, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader = DataLoader(TestSet, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    preds_all = []
    with torch.no_grad():
        for images, _labels in loader:
            images = images.to(device)
            out = model(images)
            preds = out.argmax(dim=1).cpu().numpy()
            preds_all.append(preds)

    preds_all = np.concatenate(preds_all)

    with open(LabelsPathPred, "w") as f:
        for p in preds_all:
            f.write(str(int(p)) + "\n")

    print("Saved predictions to:", LabelsPathPred)
    return preds_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ModelPath', required=True, help='Path to checkpoint e.g. ../Checkpoints_X/49model.ckpt')
    parser.add_argument('--ModelType', required=True, help='baseline | resnet20 | resnet56 | resnext29 | densenetbc100 | densenet40')

    parser.add_argument('--TestDir', required=True, help='Path to CIFAR10/Test folder containing PNGs')
    parser.add_argument('--TestLabelsPath', required=True, help='Path to LabelsTest.txt (or csv/npy/json)')
    parser.add_argument('--OutDir', default='./TestOutputs', help='Where to save pred file + confusion matrix')

    args = parser.parse_args()
    os.makedirs(args.OutDir, exist_ok=True)

    _ = SetupAll()

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5)),
    ])

    TestLabels = load_labels(args.TestLabelsPath)
    test_img_paths = sorted(glob.glob(os.path.join(args.TestDir, "*.png")), key=numeric_key)

    TestSet = CIFAR10FromPNG(test_img_paths, TestLabels, transform=transform_test)

    pred_path = os.path.join(args.OutDir, "PredOut.txt")

    preds = TestOperation(
        ImageSize=[32,32,3],
        ModelPath=args.ModelPath,
        TestSet=TestSet,
        LabelsPathPred=pred_path,
        ModelType=args.ModelType
    )

    cm = ConfusionMatrix(TestLabels, preds)
    save_confusion_matrix(cm, os.path.join(args.OutDir, "cm_test.png"), "Confusion Matrix (Test)")
    print("Saved confusion matrix image to:", os.path.join(args.OutDir, "cm_test.png"))


if __name__ == "__main__":
    main()
