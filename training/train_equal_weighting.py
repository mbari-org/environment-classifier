import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn.functional as F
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
            print("UH oh!")

        return image, torch.tensor(features, dtype=torch.float32), label


class NormalizedMultimodalDataset(MultimodalDataset):
    def __getitem__(self, idx):
        image, features, label = super().__getitem__(idx)
        features = torch.tensor(scaler.transform([features.numpy()])[0], dtype=torch.float32)
        return image, features, label

DATA_DIR = "/data/james/classifier_experiment/data"
FEATURE_CSV = "/data/james/classifier_experiment/files/features_8.csv"
EXTERNAL_FEATURES = external_feature_names
NUM_CLASSES = 2
BATCH_SIZE = 32
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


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


print("Creating dataset")

features_df = pd.read_csv('/data/james/classifier_experiment/files/features_8.csv')
features_df.set_index("filename", inplace=True)

base_dataset = MultimodalDataset(DATA_DIR, FEATURE_CSV, EXTERNAL_FEATURES, transform)
image_paths = sorted([
    os.path.basename(p)
    for p in base_dataset.image_paths  # reuse if already sorted
])
valid_filenames = [f for f in image_paths if f in features_df.index]
features_array = features_df.loc[valid_filenames, EXTERNAL_FEATURES].values
all_features = torch.tensor(features_array, dtype=torch.float32)
scaler = StandardScaler()
scaler.fit(all_features.numpy())
full_dataset = NormalizedMultimodalDataset(DATA_DIR, FEATURE_CSV, EXTERNAL_FEATURES, transform)

indices = list(range(len(full_dataset)))
labels = [label for _, label in full_dataset.image_dataset.imgs]
train_indices, test_indices = train_test_split(indices, test_size=0.1, stratify=labels, random_state=46)
print("Done loading Data")


test_loader = DataLoader(Subset(full_dataset, test_indices), batch_size=BATCH_SIZE)
final_model = MultimodalClassifier(len(EXTERNAL_FEATURES), NUM_CLASSES).to(DEVICE)
final_optimizer = torch.optim.Adam(final_model.parameters(), lr=1e-5)
final_criterion = nn.CrossEntropyLoss()
train_loader = DataLoader(Subset(full_dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
best_loss = float('inf')
best_acc = 0
print("\n=== Final Training ===")
loss_increase_count = 0
early_stop_patience = 2

best_model = final_model
for epoch in range(EPOCHS):
    final_model.train()
    epoch_loss = 0

    # Add tqdm wrapper here with description
    for images, features, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False):
        images, features, labels = images.to(DEVICE), features.to(DEVICE), labels.to(DEVICE)

        final_optimizer.zero_grad()
        outputs = final_model(images, features)
        loss = final_criterion(outputs, labels)
        loss.backward()
        final_optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch {epoch+1}: Loss = {epoch_loss / len(train_loader):.4f}")
    final_model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()  # Make sure this is defined or passed
    with torch.no_grad():
        for images, features, labels in test_loader:
            images, features,labels = images.to(DEVICE), features.to(DEVICE), labels.to(DEVICE)  # Move labels too
            outputs = final_model(images, features)

            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)  # sum loss over batch

            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    final_acc = np.mean(np.array(all_preds) == np.array(all_labels))
    avg_loss = total_loss / len(test_loader.dataset)  # average loss per example

    print(f"Test Loss: {avg_loss:.4f} | Test Accuracy: {final_acc:.4f}")

    if avg_loss > best_loss:
        loss_increase_count += 1
        print(f"Test loss increased {loss_increase_count} time(s) in a row.")
        if loss_increase_count >= early_stop_patience:
            print("Early stopping triggered. Stopping training.")
            break
    else:
        best_loss = avg_loss
        loss_increase_count = 0
        best_model = final_model



torch.save(best_model.state_dict(), "weighted_features_model_weights_8.pth")
print("FINISHED")