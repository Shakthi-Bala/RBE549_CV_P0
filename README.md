# RBE549_CV_P0

## Phase1:
To run phase1:

1.
```bash 
chmod +x /path/to/file/Wrapper.py
```
2. 
```bash
python3 /path/to/file/Wrapper.py
```

## Phase2:
To run Phase2:

1. Choose model type as first step, refer line 148 in Train.py 

2. To run Train.py 

```bash
python3 Train.py \
  --MiniBatchSize 64 \
  --NumEpochs 50 \
  --ModelType resnet20 \
  --CheckPointPath ../Checkpoints_ResNet20/ \
  --LogsPath Logs/ResNet20/ \
  --TrainDir /path/to/dir/Phase2/CIFAR10/Train \
  --TestDir  /path/to/dir/Phase2/CIFAR10/Test \
  --TrainLabelsPath /path/to/dir/Phase2/Code/TxtFiles/LabelsTrain.txt \
  --TestLabelsPath  /path/to/dir/Phase2/Code/TxtFiles/LabelsTest.txt
```
3. To run Test.py

```bash
python3 Test.py \
  --ModelType resnet20 \
  --ModelPath ../Checkpoints_ResNet20/49model.ckpt \
  --TestDir /path/to/dir/Phase2/CIFAR10/Test \
  --TestLabelsPath /path/to/dir/Code/TxtFiles/LabelsTest.txt \
  --OutDir TestOutputs/ResNet20_epoch49
```

## To visualize model architecture:

1. Run 
```bash
tensorboard serve --logdir /home/alien/YourDirectoryID_hw0/Phase2/Code/Logs/ResNet20 --port 6006 --bind_all
```