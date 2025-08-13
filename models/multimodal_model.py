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

class MultimodalClassifier(nn.Module):
    def __init__(self, num_external_features, num_classes):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.cnn_reduce = nn.Linear(2048, 1024)
        
        self.external_fc = nn.Sequential(
            nn.Linear(num_external_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1024),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.feature_weight = nn.Parameter(torch.tensor([1.0, 1.0]))
        
        self.classifier = nn.Sequential(
            nn.Linear(1024 + 1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, image, external_features=None):
        if external_features is None:
            external_features = torch.zeros(image.size(0), self.external_fc[0].in_features, device=image.device)
        
        x = self.conv1(image)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x_img = self.pool(x).view(image.size(0), -1)
        x_img = self.cnn_reduce(x_img)
        
        x_ext = self.external_fc(external_features)
        
        weights = F.normalize(self.feature_weight, p=1, dim=0)
        x_img = x_img * weights[0]
        x_ext = x_ext * weights[1]
        
        x = torch.cat((x_img, x_ext), dim=1)
        out = self.classifier(x)
        return out

class MultimodalDataset(Dataset):
    def __init__(self, root_dir, feature_csv, external_feature_names, transform=None):
        self.image_dataset = ImageFolder(root_dir, transform=transform)
        self.image_paths = [p for p, _ in self.image_dataset.imgs]
        self.labels = [label for _, label in self.image_dataset.imgs]
        self.transform = transform

        self.features_df = pd.read_csv(feature_csv)
        self.features_df.set_index("filename", inplace=True)
        self.external_feature_names = external_feature_names 

    def __len__(self):
        return len(self.image_dataset)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = self.image_dataset.loader(img_path)

        if self.transform:
            image = self.transform(image)

        filename = os.path.basename(img_path)
        if filename in self.features_df.index:
            features = self.features_df.loc[filename, self.external_feature_names].values.astype(float)
        else:
            features = [0.0] * len(self.external_feature_names)

        return image, torch.tensor(features, dtype=torch.float32), label


class NormalizedMultimodalDataset(MultimodalDataset):
    def __getitem__(self, idx):
        image, features, label = super().__getitem__(idx)
        features = torch.tensor(scaler.transform([features.numpy()])[0], dtype=torch.float32)
        return image, features, label