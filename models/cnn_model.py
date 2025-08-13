from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn       
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from comet_ml import Experiment
from tqdm import tqdm
import joblib

external_feature_names = [
    "Sea Anemones",
    "Flatfish",
    "Eels",
    "Gastropods",
    "Sharks",
    "Chimaeras",
    "Sea stars",
    "Feather stars and sea lilies",
    "Sea cucumbers",
    "Urchins",
    "Glass sponges",
    "Sea fans",
    "Soft corals",
    "Sea pens",
    "Stony corals",
    "Black corals",
    "Crabs",
    "Shrimps",
    "Squat lobsters",
    "Barnacles",
    "Sea spiders",
    "Worms",
    "Brittle Stars",
    "Tube-Dwelling Anemones",
    "Demosponges ",
    "Zoanthids",
    "Clams",
    "Bony fishes",
    "Eel-like",
    "Rays and Skates",
    "Cephalopods",
    "Pteropods",
    "Amphipod-like",
    "Isopods",
    "Medusae",
    "Calycophorae",
    "Physonectae",
    "Lobata-like",
    "Beroidae",
    "Appendicularia",
    "Pyrosome",
    "Salps",
    "Worm-like",
    "Arrow Worms",
    "Cydippida"
]


class MonomodalClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=True)
        
        # Extract initial layers
        self.conv1 = resnet.conv1       # Conv layer (3→64 channels)
        self.bn1 = resnet.bn1           # BatchNorm for conv1 output
        self.relu = resnet.relu         # ReLU activation
        self.maxpool = resnet.maxpool   # MaxPool
        
        # Residual layers
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # Adaptive average pooling (output size 1x1)
        self.avgpool = resnet.avgpool
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # Forward through ResNet backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)           # Shape: [B, 2048, 1, 1]
        x = torch.flatten(x, 1)       # Shape: [B, 2048]

        # Classification head
        x = self.classifier(x)
        return x



class MonomodalDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_dataset = ImageFolder(root_dir, transform=transform)
        self.image_paths = [p for p, _ in self.image_dataset.imgs]
        self.labels = [label for _, label in self.image_dataset.imgs]
        self.transform = transform

    def __len__(self):
        return len(self.image_dataset)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = self.image_dataset.loader(img_path)

        if self.transform:
            image = self.transform(image)

        return image, label