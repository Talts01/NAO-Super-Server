import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import timm
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torchvision.datasets import ImageFolder

labels = {0: "Dog Lie", 1: "Dog Sit", 2: "Dog Stand"}
class_to_idx = {v: k for k, v in labels.items()}

def resize_and_split_images(input_folder, output_folder, image_size=(224, 224), train_ratio=0.7, val_ratio=0.2):
    """
    Ridimensiona le immagini e le divide in train, validation e test set.
    :param input_folder: Cartella contenente il dataset originale delle pose
    :param output_folder: Cartella di destinazione per i dataset ripartiti
    :param image_size: Risoluzione target delle immagini
    :param train_ratio: Quota percentuale del dataset dedicata al training
    :param val_ratio: Quota percentuale del dataset dedicata alla validazione
    """
    transform = transforms.Resize(image_size)
    pose_classes = ['lie', 'sit', 'stand']

    for split in ['train', 'val', 'test']:
        for pose in pose_classes:
            os.makedirs(os.path.join(output_folder, split, pose), exist_ok=True)

    images = []
    for class_folder in os.listdir(input_folder):
        class_path = os.path.join(input_folder, class_folder)
        if os.path.isdir(class_path):
            for img_file in os.listdir(class_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    emotion = None
                    for em in pose_classes:
                        if em in img_file.lower():
                            emotion = em
                            break
                    if emotion:
                        images.append((os.path.join(class_path, img_file), img_file, emotion))

    random.shuffle(images)

    train_end = int(len(images) * train_ratio)
    val_end = train_end + int(len(images) * val_ratio)

    for i, (img_path, img_file, emotion) in enumerate(images):
        img = Image.open(img_path).convert("RGB")
        img_resized = transform(img)

        if i < train_end:
            dest_folder = os.path.join(output_folder, 'train', emotion)
        elif i < val_end:
            dest_folder = os.path.join(output_folder, 'val', emotion)
        else:
            dest_folder = os.path.join(output_folder, 'test', emotion)

        img_resized.save(os.path.join(dest_folder, img_file))

    print(f"Immagini ridimensionate e suddivise in cartelle per emozioni in train, val, e test.")

class DatasetPose(Dataset):
    """
    Dataset PyTorch personalizzato basato su ImageFolder per la classificazione delle pose.
    """
    def __init__(self, image_folder, transform=None):
        """
        Inizializza il dataset.
        :param image_folder: Cartella principale delle immagini
        :param transform: Trasformazioni torchvision da applicare
        """
        self.data = ImageFolder(image_folder, transform=transform)

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)

    @property
    def classes(self):
        return self.data.classes

class PoseClassifier(nn.Module):
    """
    Rete neurale basata su EfficientNet B0 per la classificazione delle pose dei cani.
    """
    def __init__(self, num_classes=3):
        """
        Inizializza l'architettura del classificatore.
        :param num_classes: Numero di classi di pose (default=3)
        """
        super(PoseClassifier, self).__init__()
        self.base_model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
        self.enet_out_size = 1280
        self.classifier = nn.Linear(self.enet_out_size, num_classes)

    def forward(self, x):
        x = self.base_model(x)
        output = self.classifier(x)
        return output

def loader(train_path, val_path, test_path):
    """
    Configura le pipeline di caricamento dati e data augmentation per i loader.
    :param train_path: Cartella del dataset di addestramento
    :param val_path: Cartella del dataset di validazione
    :param test_path: Cartella del dataset di test
    :return: Tupla contenente i tre DataLoader (train, valid, test)
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_dataset = DatasetPose(train_path, transform=train_transform)
    valid_dataset = DatasetPose(val_path, transform=val_test_transform)
    test_dataset = DatasetPose(test_path, transform=val_test_transform)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    return train_loader, valid_loader, test_loader

def train_function(model, train_path, valid_path, test_path):
    """
    Esegue l'addestramento del classificatore delle pose.
    :param model: Modello neurale da addestrare
    :param train_path: Cartella dataset di addestramento
    :param valid_path: Cartella dataset di validazione
    :param test_path: Cartella dataset di test
    :return: Tupla contenente le perdite di addestramento e di validazione per epoca
    """
    train_loss, val_losses = [], []
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    train_loader, valid_loader, test_loader = loader(train_path, valid_path, test_path)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 10

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        train_l = running_loss / len(train_loader)
        train_loss.append(train_l)

        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)
        val_l = running_loss / len(valid_loader)
        val_losses.append(val_l)
        print(f"Epoch {epoch + 1}/{num_epochs} - Train loss: {train_l} - Val loss: {val_l}")

    torch.save(model.state_dict(), "modelPose2.pth")
    return train_loss, val_losses

def show_graph(train_loss, val_losses):
    """
    Visualizza l'andamento delle perdite di training e validation.
    :param train_loss: Lista delle perdite di addestramento
    :param val_losses: Lista delle perdite di validazione
    """
    plt.plot(train_loss, label='Train loss')
    plt.plot(val_losses, label='Val loss')
    plt.legend()
    plt.title("Loss vs Epoch")
    plt.show()

def load_model(model_path, num_classes=6):
    """
    Carica lo stato dei pesi del modello del classificatore delle pose.
    :param model_path: Percorso del file dei pesi (.pth)
    :param num_classes: Numero di classi di output
    :return: Modello configurato in modalità eval
    """
    model = PoseClassifier(num_classes)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model

def predict_image(model, image_path):
    """
    Esegue la predizione della posa su una singola immagine.
    :param model: Modello neurale configurato
    :param image_path: Percorso del file dell'immagine
    :return: Tupla contenente (etichetta_posa, confidenza_in_percentuale)
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    labels = {0: 'Lie', 1: 'Sit', 2: 'Stand'}
    predicted_label = labels[predicted.item()]
    confidence_percentage = confidence.item() * 100

    return predicted_label, confidence_percentage
