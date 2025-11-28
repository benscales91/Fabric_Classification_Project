import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os


# --- CONFIGURATION (Simplified) ---
# IMPORTANT: This path points to the new parent folder containing 'train' and 'val'
DATA_ROOT = r'C:\Users\Ben\OneDrive\Data Science\Textiles project\TFD_Reorganized_Dataset'
BATCH_SIZE = 32
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
# Note: You no longer need train_test_split here!

# --- 2. DATA PREPARATION & LOADING (Simplified) ---

# Define transformations (Same as before)
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# Load the data using the built-in ImageFolder class
# ImageFolder automatically labels images based on their parent folder name ('001', '002', etc.)
print("Loading Data...")
image_datasets = {
    x: datasets.ImageFolder(os.path.join(DATA_ROOT, x), data_transforms[x])
    for x in ['train', 'val']
}

# Create data loaders
dataloaders = {
    x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=True if x == 'train' else False, num_workers=0)
    for x in ['train', 'val']
}

NUM_CLASSES = len(image_datasets['train'].classes)
class_names = image_datasets['train'].classes

print(f"Found {NUM_CLASSES} classes: {class_names}")

import torchvision.models as models

# --- 1. MODEL DEFINITION (Transfer Learning) ---

# Load a pre-trained model (e.g., ResNet18)
model_ft = models.resnet18(weights='IMAGENET1K_V1')

# Get the number of input features for the final fully-connected layer
num_ftrs = model_ft.fc.in_features

# Replace the final layer to match your 10 classes
# nn.Linear(in_features, out_features)
model_ft.fc = nn.Linear(num_ftrs, NUM_CLASSES)

# Move the model to the appropriate device (CPU or GPU)
model = model_ft.to(DEVICE)

# Define Loss function and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 2. TRAINING LOOP ---
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
dataset_sizes = {'train': len(image_datasets['train']), 'val': len(image_datasets['val'])}

print("Starting Training...")
for epoch in range(NUM_EPOCHS):
    print(f'Epoch {epoch}/{NUM_EPOCHS - 1}')
    print('-' * 10)

    # Each epoch has a training and validation phase
    for phase in ['train', 'val']:
        if phase == 'train':
            model.train()  # Set model to training mode
        else:
            model.eval()  # Set model to evaluate mode

        running_loss = 0.0
        running_corrects = 0

        # Iterate over data
        for inputs, labels in dataloaders[phase]:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass: track gradients only if in training phase
            with torch.set_grad_enabled(phase == 'train'):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                # Backward + optimize only if in training phase
                if phase == 'train':
                    loss.backward()
                    optimizer.step()

                    # Statistics
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / dataset_sizes[phase]
        epoch_acc = running_corrects.double() / dataset_sizes[phase]

        print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

print("\nTraining complete.")