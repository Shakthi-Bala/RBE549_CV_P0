#!/usr/bin/env python3

"""
RBE/CS549 Spring 2022: Computer Vision
Homework 0: Alohomora: Phase 2 Starter Code

Colab file can be found at:
    https://colab.research.google.com/drive/1FUByhYCYAfpl8J9VxMQ1DcfITpY8qgsF

Author(s): 
Prof. Nitin J. Sanket (nsanket@wpi.edu), Lening Li (lli4@wpi.edu), Gejji, Vaishnavi Vivek (vgejji@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Code adapted from CMSC733 at the University of Maryland, College Park.
"""

# Dependencies:
# opencv, do (pip install opencv-python)
# skimage, do (apt install python-skimage)
# termcolor, do (pip install termcolor)


import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torch.optim import AdamW
from torchvision.datasets import CIFAR10
import cv2
import sys
import os
import numpy as np
import random
import skimage
import PIL
import os
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import time
from torchvision.transforms import ToTensor
import argparse
import shutil
import string
from termcolor import colored, cprint
import math as m
from tqdm.notebook import tqdm
from sklearn.metrics import confusion_matrix
import json

#######################
#Utils from misc folder
import Misc.MiscUtils as iu
#######################

from Network.Network import ResNetCIFAR, ResNeXtCIFAR, DenseNetCIFAR
from torch.utils.data import DataLoader
from Network.Network import loss_fn
from Misc.MiscUtils import *
from Misc.DataUtils import *



# Don't generate pyc codes
sys.dont_write_bytecode = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
def GenerateBatch(TrainSet, TrainLabels, ImageSize, MiniBatchSize):
    """
    Inputs: 
    TrainSet - Variable with Subfolder paths to train files
    NOTE that Train can be replaced by Val/Test for generating batch corresponding to validation (held-out testing in this case)/testing
    TrainLabels - Labels corresponding to Train
    NOTE that TrainLabels can be replaced by Val/TestLabels for generating batch corresponding to validation (held-out testing in this case)/testing
    ImageSize is the Size of the Image
    MiniBatchSize is the size of the MiniBatch
   
    Outputs:
    I1Batch - Batch of images
    LabelBatch - Batch of one-hot encoded labels 
    """
    I1Batch = []
    LabelBatch = []
    
    ImageNum = 0
    while ImageNum < MiniBatchSize:
        # Generate random image
        # RandIdx = random.randint(0, len(TrainSet)-1)
        
        ImageNum += 1
        
          ##########################################################
          # Add any standardization or data augmentation here!
          ##########################################################

        # I1, Label = TrainSet[RandIdx]

        # Append All Images and Mask
        # I1Batch.append(I1)
        # LabelBatch.append(torch.tensor(Label))
        
    return torch.stack(I1Batch), torch.stack(LabelBatch)


def PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile):
    """
    Prints all stats with all arguments
    """
    print('Number of Epochs Training will run for ' + str(NumEpochs))
    print('Factor of reduction in training data is ' + str(DivTrain))
    print('Mini Batch Size ' + str(MiniBatchSize))
    print('Number of Training Images ' + str(NumTrainSamples))
    if LatestFile is not None:
        print('Loading latest checkpoint with the name ' + LatestFile)              

def evaluate(model, loader, device):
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

def get_preds_and_labels(model, loader, device):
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


def TrainOperation(TrainLabels, NumTrainSamples, ImageSize,
                   NumEpochs, MiniBatchSize, SaveCheckPoint, CheckPointPath,
                   DivTrain, LatestFile, TrainSet, LogsPath, transform_test):
    """
    Inputs: 
    TrainLabels - Labels corresponding to Train/Test
    NumTrainSamples - length(Train)
    ImageSize - Size of the image
    NumEpochs - Number of passes through the Train data
    MiniBatchSize is the size of the MiniBatch
    SaveCheckPoint - Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    CheckPointPath - Path to save checkpoints/model
    DivTrain - Divide the data by this number for Epoch calculation, use if you have a lot of dataor for debugging code
    LatestFile - Latest checkpointfile to continue training
    TrainSet - The training dataset
    LogsPath - Path to save Tensorboard Logs
    Outputs:
    Saves Trained network in CheckPointPath and Logs to LogsPath
    """
    # Initialize the model
    model = ResNetCIFAR(layers=(2,2,2,2), num_classes=10).to(device)
    # model = ResNeXtCIFAR(layers=(2,2,2,2), num_classes=10, cardinality=8, base_width=4).to(device)
    # model = DenseNetCIFAR(growth_rate=12, block_layers=(6,12,24,16), num_classes=10).to(device)

    Optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Writer = SummaryWriter(LogsPath)

    print("Trainable parameters:", count_params(model))
    print("Optimizer:", Optimizer)
    print("Batch size:", MiniBatchSize)

    # TensorBoard graph (architecture) - ONCE
    dummy = torch.randn(1, 3, 32, 32).to(device)
    Writer.add_graph(model, dummy)
    Writer.flush()

    # store epoch metrics for plots/files - ONCE
    history = {
        "train_loss": [], "train_acc": [],
        "test_loss": [], "test_acc": []
    }
    StartEpoch = 0
    # ---- Create loaders ONCE ----
    test_set = torchvision   .datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    train_loader = DataLoader(TrainSet, batch_size=MiniBatchSize, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=MiniBatchSize, shuffle=False, num_workers=2, pin_memory=True)

    # ---- training loop ----
    for Epochs in range(StartEpoch, NumEpochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            out = model(images)
            loss = loss_fn(out, labels)

            Optimizer.zero_grad()
            loss.backward()
            Optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = out.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        train_loss_epoch = running_loss / running_total
        train_acc_epoch  = running_correct / running_total
        test_loss_epoch, test_acc_epoch = evaluate(model, test_loader, device)

        print(f"Epoch {Epochs}: train_loss={train_loss_epoch:.4f} train_acc={train_acc_epoch:.4f} "
            f"test_loss={test_loss_epoch:.4f} test_acc={test_acc_epoch:.4f}")

        # log to tensorboard
        Writer.add_scalar("Loss/train_epoch", train_loss_epoch, Epochs)
        Writer.add_scalar("Acc/train_epoch", train_acc_epoch, Epochs)
        Writer.add_scalar("Loss/test_epoch", test_loss_epoch, Epochs)
        Writer.add_scalar("Acc/test_epoch", test_acc_epoch, Epochs)
        Writer.flush()

        # append to history
        history["train_loss"].append(train_loss_epoch)
        history["train_acc"].append(train_acc_epoch)
        history["test_loss"].append(test_loss_epoch)
        history["test_acc"].append(test_acc_epoch)

        # save checkpoint each epoch
        SaveName = CheckPointPath + str(Epochs) + 'model.ckpt'
        torch.save({
            'epoch': Epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': Optimizer.state_dict()
        }, SaveName)
        print('\n' + SaveName + ' Model Saved...')
        

        

        # store epoch metrics for plots/files
        


    with open(os.path.join(LogsPath, "epoch_metrics.json"), "w") as f:
        json.dump(history, f, indent=2)
    print("Saved:", os.path.join(LogsPath, "epoch_metrics.json"))

    # Plot curves (NOT over iterations, over epochs)
    epochs = np.arange(len(history["train_loss"]))

    plt.figure()
    plt.plot(epochs, history["train_acc"])
    plt.title("Train Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(LogsPath, "train_acc_epoch.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["test_acc"])
    plt.title("Test Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(LogsPath, "test_acc_epoch.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["train_loss"])
    plt.title("Train Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(LogsPath, "train_loss_epoch.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["test_loss"])
    plt.title("Test Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(LogsPath, "test_loss_epoch.png"), dpi=200)
    plt.close()

    print("Saved plots in:", LogsPath)

    # Confusion matrices
    y_true_tr, y_pred_tr = get_preds_and_labels(model, train_loader, device)
    cm_train = confusion_matrix(y_true_tr, y_pred_tr)
    save_confusion_matrix(cm_train, os.path.join(LogsPath, "cm_train.png"), "Confusion Matrix (Train)")

    y_true_te, y_pred_te = get_preds_and_labels(model, test_loader, device)
    cm_test = confusion_matrix(y_true_te, y_pred_te)
    save_confusion_matrix(cm_test, os.path.join(LogsPath, "cm_test.png"), "Confusion Matrix (Test)")

    print("Saved confusion matrices: cm_train.png, cm_test.png")



def main():
    """
    Inputs: 
    None
    Outputs:
    Runs the Training and testing code based on the Flag
    """
    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--CheckPointPath', default='../Checkpoints/', help='Path to save Checkpoints, Default: ../Checkpoints/')
    Parser.add_argument('--NumEpochs', type=int, default=50, help='Number of Epochs to Train for, Default:50')
    Parser.add_argument('--DivTrain', type=int, default=1, help='Factor to reduce Train data by per epoch, Default:1')
    Parser.add_argument('--MiniBatchSize', type=int, default=1, help='Size of the MiniBatch to use, Default:1')
    Parser.add_argument('--LoadCheckPoint', type=int, default=0, help='Load Model from latest Checkpoint from CheckPointsPath?, Default:0')
    Parser.add_argument('--LogsPath', default='Logs/', help='Path to save Logs for Tensorboard, Default=Logs/')
    Parser.add_argument('--BasePath', default='..', help='Base path for TxtFiles/ and data (Default: ..)')

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])

    TrainSet = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )

    Args = Parser.parse_args()
    NumEpochs = Args.NumEpochs
    DivTrain = float(Args.DivTrain)
    MiniBatchSize = Args.MiniBatchSize
    LoadCheckPoint = Args.LoadCheckPoint
    CheckPointPath = Args.CheckPointPath
    LogsPath = Args.LogsPath

    
    # Setup all needed parameters including file reading
    BasePath = Args.BasePath
    DirNamesTrain, SaveCheckPoint, ImageSize, NumTrainSamples, TrainLabels, NumClasses = SetupAll('.', CheckPointPath)


    # Find Latest Checkpoint File
    if LoadCheckPoint==1:
        LatestFile = FindLatestModel(CheckPointPath)
    else:
        LatestFile = None
    
    # Pretty print stats
    PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile)

    TrainOperation(TrainLabels, NumTrainSamples, ImageSize,
               NumEpochs, MiniBatchSize, SaveCheckPoint, CheckPointPath,
               DivTrain, LatestFile, TrainSet, LogsPath, transform_test)
    
    print("Batch size:", MiniBatchSize)



    
if __name__ == '__main__':
    main()
 
