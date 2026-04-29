import os, json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = r"C:\Users\Mrunali\Downloads\archive\dataset"
MODEL_PATH = "main/model.pth"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5
LR = 0.0001
DEVICE = torch.device("cpu")

print("Step 1: Loading data...")

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

full = datasets.ImageFolder(DATA_DIR, transform=train_tf)
val_size = int(0.2 * len(full))
train_size = len(full) - val_size
train_ds, val_ds = random_split(full, [train_size, val_size])
val_ds.dataset.transform = val_tf

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
print(f"Classes: {full.classes}")
print(f"Train: {train_size} | Val: {val_size}")

print("Step 2: Loading model...")
model = models.efficientnet_b0(weights="IMAGENET1K_V1")
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
history = {"train_loss":[], "val_loss":[], "val_acc":[]}

print("Step 3: Training started...")
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            out = model(images)
            val_loss += criterion(out, labels).item()
            preds = out.argmax(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

    acc = 100.*correct/total
    history["train_loss"].append(train_loss/len(train_loader))
    history["val_loss"].append(val_loss/len(val_loader))
    history["val_acc"].append(acc)
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {acc:.2f}%")

torch.save(model.state_dict(), MODEL_PATH)
print("Model saved!")

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=full.classes))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=full.classes, yticklabels=full.classes, cmap='Blues')
plt.title('Confusion Matrix')
plt.savefig('main/confusion_matrix.png')

plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Val Loss")
plt.legend(); plt.title("Loss")
plt.subplot(1,2,2)
plt.plot(history["val_acc"], color='green', label="Val Acc")
plt.legend(); plt.title("Accuracy")
plt.savefig('main/training_curves.png')
print("Done! Final Accuracy:", history["val_acc"][-1])