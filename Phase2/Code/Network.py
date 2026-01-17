import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def accuracy(outputs, labels):
    _, preds = torch.max(outputs, dim=1)
    return torch.tensor(torch.sum(preds == labels).item() / len(preds))


def loss_fn(out, labels):
    return F.cross_entropy(out, labels)


class ImageClassificationBase(nn.Module):
    def training_step(self, batch):
        images, labels = batch
        out = self(images)
        loss = loss_fn(out, labels)
        return loss

    def validation_step(self, batch):
        images, labels = batch
        out = self(images)
        loss = loss_fn(out, labels)
        acc = accuracy(out, labels)
        return {"loss": loss.detach(), "acc": acc}

    def validation_epoch_end(self, outputs):
        batch_losses = [x["loss"] for x in outputs]
        epoch_loss = torch.stack(batch_losses).mean()
        batch_accs = [x["acc"] for x in outputs]
        epoch_acc = torch.stack(batch_accs).mean()
        return {"loss": epoch_loss.item(), "acc": epoch_acc.item()}

    def epoch_end(self, epoch, result):
        print("Epoch [{}], loss: {:.4f}, acc: {:.4f}".format(epoch, result["loss"], result["acc"]))


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),  # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.shortcut = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ResNetCIFAR(nn.Module):
    def __init__(self, block=BasicBlock, layers=(3, 3, 3), num_classes=10):
        super().__init__()
        self.block = block

        if len(layers) not in (3, 4):
            raise ValueError("ResNetCIFAR: layers must be a tuple of length 3 ")

        self.in_c = 16  
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.in_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.in_c),
            nn.ReLU(inplace=True),
        )

        if len(layers) == 3:
            self.layer1 = self._make_layer(block, 16, layers[0], stride=1)
            self.layer2 = self._make_layer(block, 32, layers[1], stride=2)
            self.layer3 = self._make_layer(block, 64, layers[2], stride=2)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(64 * block.expansion, num_classes)
            self._is_cifar3stage = True
        else:
            self.in_c = 64
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
            self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
            self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)
            self._is_cifar3stage = False

    def _make_layer(self, block, out_c, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        blocks = []
        for s in strides:
            blocks.append(block(self.in_c, out_c, stride=s))
            self.in_c = out_c * block.expansion
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        if not self._is_cifar3stage:
            x = self.layer4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)



class ResNeXtBlock(nn.Module):
    expansion = 4  

    def __init__(self, in_c, out_c, stride=1, cardinality=8, base_width=4):
        super().__init__()

        width = int(cardinality * base_width * (out_c / 64.0))

        self.conv1 = nn.Conv2d(in_c, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)

        self.conv2 = nn.Conv2d(
            width, width, kernel_size=3, stride=stride, padding=1,
            groups=cardinality, bias=False
        )
        self.bn2 = nn.BatchNorm2d(width)

        self.conv3 = nn.Conv2d(width, out_c * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_c * self.expansion)

        self.shortcut = nn.Identity()
        if stride != 1 or in_c != out_c * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c * self.expansion)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ResNeXtCIFAR(nn.Module):
    def __init__(self, layers=(3, 3, 3), num_classes=10, cardinality=8, base_width=4):
        super().__init__()

        if len(layers) not in (3, 4):
            raise ValueError("ResNeXtCIFAR: layers must be a tuple of length 3 ")

        self.cardinality = cardinality
        self.base_width = base_width

        # CIFAR-style stem
        self.in_c = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        if len(layers) == 3:
            self.layer1 = self._make_layer(64, layers[0], stride=1)
            self.layer2 = self._make_layer(128, layers[1], stride=2)
            self.layer3 = self._make_layer(256, layers[2], stride=2)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(256 * ResNeXtBlock.expansion, num_classes)
            self._is_cifar3stage = True
        else:
            self.layer1 = self._make_layer(64, layers[0], stride=1)
            self.layer2 = self._make_layer(128, layers[1], stride=2)
            self.layer3 = self._make_layer(256, layers[2], stride=2)
            self.layer4 = self._make_layer(512, layers[3], stride=2)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * ResNeXtBlock.expansion, num_classes)
            self._is_cifar3stage = False

    def _make_layer(self, out_c, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        blocks = []
        for s in strides:
            blocks.append(
                ResNeXtBlock(
                    self.in_c, out_c, stride=s,
                    cardinality=self.cardinality, base_width=self.base_width
                )
            )
            self.in_c = out_c * ResNeXtBlock.expansion
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        if not self._is_cifar3stage:
            x = self.layer4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class DenseLayer(nn.Module):
    def __init__(self, in_c, growth_rate):
        super().__init__()
        inter_c = 4 * growth_rate 

        self.bn1 = nn.BatchNorm2d(in_c)
        self.conv1 = nn.Conv2d(in_c, inter_c, kernel_size=1, bias=False)

        self.bn2 = nn.BatchNorm2d(inter_c)
        self.conv2 = nn.Conv2d(inter_c, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x), inplace=True))
        out = self.conv2(F.relu(self.bn2(out), inplace=True))
        return torch.cat([x, out], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, num_layers, in_c, growth_rate):
        super().__init__()
        layers = []
        c = in_c
        for _ in range(num_layers):
            layers.append(DenseLayer(c, growth_rate))
            c += growth_rate
        self.block = nn.Sequential(*layers)
        self.out_c = c

    def forward(self, x):
        return self.block(x)


class Transition(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        return self.net(x)


class DenseNetCIFAR(nn.Module):
    def __init__(self,
                 growth_rate=12,
                 block_layers=None,
                 num_classes=10,
                 init_channels=24,
                 compression=0.5,
                 depth=100):
        super().__init__()

        if block_layers is None:
            if (depth - 4) % 6 != 0:
                raise ValueError("DenseNetCIFAR: depth must satisfy (depth-4) % 6 == 0 ")
            n = (depth - 4) // 6
            block_layers = (n, n, n)

        if len(block_layers) != 3:
            raise ValueError("DenseNetCIFAR (paper CIFAR) expects exactly 3 dense blocks")

        self.growth_rate = growth_rate
        self.compression = compression

        self.stem = nn.Conv2d(3, init_channels, kernel_size=3, padding=1, bias=False)
        c = init_channels

        self.blocks = nn.ModuleList()
        self.trans = nn.ModuleList()

        for i, n_layers in enumerate(block_layers):
            db = DenseBlock(n_layers, c, growth_rate)
            self.blocks.append(db)
            c = db.out_c
            if i != len(block_layers) - 1:
                out_c = int(c * compression)
                self.trans.append(Transition(c, out_c))
                c = out_c

        self.final_bn = nn.BatchNorm2d(c)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        x = self.stem(x)
        for i, db in enumerate(self.blocks):
            x = db(x)
            if i < len(self.trans):
                x = self.trans[i](x)
        x = F.relu(self.final_bn(x), inplace=True)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
