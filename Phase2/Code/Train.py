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
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import ExponentialLR
from PIL import Image
from sklearn.metrics import confusion_matrix

from Network.Network import ResNetCIFAR, ResNeXtCIFAR, DenseNetCIFAR, BaselineCNN
from Network.Network import loss_fn

sys.dont_write_bytecode = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CIFAR10FromPNG(Dataset):
    def __init__(self, img_paths, labels, transform=None):
        assert len(img_paths) == len(labels), (
            f"Mismatch: {len(img_paths)} images vs {len(labels)} labels"
        )
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = int(self.labels[idx])
        return img, label


def numeric_key(path: str) -> int:
    return int(os.path.splitext(os.path.basename(path))[0])


class AddGaussianNoise(object):
    def __init__(self, mean=0.0, std=0.05, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() > self.p:
            return tensor
        noise = torch.randn_like(tensor) * self.std + self.mean
        tensor = tensor + noise
        return torch.clamp(tensor, 0.0, 1.0)


def evaluate(model, loader):
    model.eval()
    total, correct = 0, 0
    total_loss = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            loss = loss_fn(out, labels)
            total_loss += loss.item() * images.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_preds_and_labels(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            out = model(images)
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())
    return np.concatenate(all_labels), np.concatenate(all_preds)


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
        return DenseNetCIFAR(num_classes=num_classes)  # your default should be BC-100, k=12
    if model_type == "densenet40":
        return DenseNetCIFAR(depth=40, growth_rate=12, init_channels=24, num_classes=num_classes)

    raise ValueError("Unknown --ModelType. Use one of: baseline, resnet20, resnet56, resnext29, densenetbc100, densenet40")


def TrainOperation(
    TrainSet,
    TestSet,
    NumEpochs,
    MiniBatchSize,
    CheckPointPath,
    LogsPath,
    ModelType
):
    os.makedirs(CheckPointPath, exist_ok=True)
    os.makedirs(LogsPath, exist_ok=True)

    model = build_model(ModelType, num_classes=10).to(device)

    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ExponentialLR(optimizer, gamma=0.9)
    writer = SummaryWriter(LogsPath)

    print("ModelType:", ModelType)
    print("Trainable parameters:", count_params(model))
    print("Optimizer:", optimizer)
    print("Batch size:", MiniBatchSize)

    try:
        dummy = torch.randn(1, 3, 32, 32, device=device)
        writer.add_graph(model, dummy)
        writer.flush()
    except Exception as e:
        print("Error occurs, No graph saved")
        print(e)

    train_loader = DataLoader(TrainSet, batch_size=MiniBatchSize, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(TestSet,  batch_size=MiniBatchSize, shuffle=False, num_workers=2, pin_memory=True)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    for epoch in range(NumEpochs):
        model.train()
        running_loss, running_correct, running_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            out = model(images)
            loss = loss_fn(out, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = out.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / running_total
        train_acc  = running_correct / running_total
        test_loss, test_acc = evaluate(model, test_loader)

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
        )

        writer.add_scalar("Loss/train_epoch", train_loss, epoch)
        writer.add_scalar("Acc/train_epoch", train_acc, epoch)
        writer.add_scalar("Loss/test_epoch", test_loss, epoch)
        writer.add_scalar("Acc/test_epoch", test_acc, epoch)

        scheduler.step()
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)
        writer.flush()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        ckpt_path = os.path.join(CheckPointPath, f"{epoch}model.ckpt")
        torch.save(
            {"epoch": epoch,
             "model_type": ModelType,
             "model_state_dict": model.state_dict(),
             "optimizer_state_dict": optimizer.state_dict()},
            ckpt_path
        )
        print(ckpt_path, "Model Saved...")

    writer.flush()
    writer.close()

    # Save metrics
    with open(os.path.join(LogsPath, "epoch_metrics.json"), "w") as f:
        json.dump(history, f, indent=2)
    print("Saved:", os.path.join(LogsPath, "epoch_metrics.json"))

    # Plots (epoch-level)
    epochs = np.arange(len(history["train_loss"]))

    plt.figure()
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["test_acc"], label="Test Acc")
    plt.title("Train vs Test Accuracy (Epoch)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(LogsPath, "acc_train_vs_test_epoch.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["test_loss"], label="Test Loss")
    plt.title("Train vs Test Loss (Epoch)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(LogsPath, "loss_train_vs_test_epoch.png"), dpi=200)
    plt.close()

    # Confusion matrices
    y_true_tr, y_pred_tr = get_preds_and_labels(model, train_loader)
    cm_train = confusion_matrix(y_true_tr, y_pred_tr)
    save_confusion_matrix(cm_train, os.path.join(LogsPath, "cm_train.png"), "Confusion Matrix (Train)")

    y_true_te, y_pred_te = get_preds_and_labels(model, test_loader)
    cm_test = confusion_matrix(y_true_te, y_pred_te)
    save_confusion_matrix(cm_test, os.path.join(LogsPath, "cm_test.png"), "Confusion Matrix (Test)")

    print("Saved confusion matrices: cm_train.png, cm_test.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--CheckPointPath', default='../Checkpoints/', help='Path to save checkpoints')
    parser.add_argument('--NumEpochs', type=int, default=50)
    parser.add_argument('--MiniBatchSize', type=int, default=64)
    parser.add_argument('--LogsPath', default='Logs/')

    parser.add_argument('--ModelType', default='baseline',
                        help='baseline | resnet20 | resnet56 | resnext29 | densenetbc100 | densenet40')

    parser.add_argument('--TrainLabelsPath', required=True, help='Path to Train labels file (txt/csv/npy/json)')
    parser.add_argument('--TestLabelsPath', required=True, help='Path to Test labels file (txt/csv/npy/json)')

    parser.add_argument('--TrainDir', required=True, help='Path to CIFAR10/Train folder containing PNGs')
    parser.add_argument('--TestDir', required=True, help='Path to CIFAR10/Test folder containing PNGs')

    args = parser.parse_args()

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)], p=0.5),
        transforms.ToTensor(),
        AddGaussianNoise(std=0.05, p=0.5),
        transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5)),
    ])

    TrainLabels = load_labels(args.TrainLabelsPath)
    TestLabels  = load_labels(args.TestLabelsPath)

    train_img_paths = sorted(glob.glob(os.path.join(args.TrainDir, "*.png")), key=numeric_key)
    test_img_paths  = sorted(glob.glob(os.path.join(args.TestDir, "*.png")),  key=numeric_key)

    TrainSet = CIFAR10FromPNG(train_img_paths, TrainLabels, transform=transform_train)
    TestSet  = CIFAR10FromPNG(test_img_paths,  TestLabels,  transform=transform_test)

    print("Train images:", len(TrainSet), "Test images:", len(TestSet))

    TrainOperation(
        TrainSet=TrainSet,
        TestSet=TestSet,
        NumEpochs=args.NumEpochs,
        MiniBatchSize=args.MiniBatchSize,
        CheckPointPath=args.CheckPointPath,
        LogsPath=args.LogsPath,
        ModelType=args.ModelType
    )


if __name__ == "__main__":
    main()
