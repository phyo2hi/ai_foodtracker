"""Fine-tune a ResNet-18 to classify single-food photos.

Expected folders (ImageFolder uses each subfolder name as its class label):

dataset/
    train/
        banana/       image1.jpg ...
        chicken_breast/
        rice/
    val/
        banana/
        chicken_breast/
        rice/

Run from the project folder with:
    python train_food_classifier.py --data-dir dataset

The saved checkpoint includes class names so a later prediction script can map
the model's output back to a food. Nutrition estimates should be implemented as
a separate lookup/calculator layer; image classification alone cannot reliably
measure portion size or calories.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Train a food photo classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"),
                        help="Folder containing train/ and val/ (default: dataset)")
    parser.add_argument("--output", type=Path, default=Path("food_resnet18.pth"),
                        help="Where to save the best model (default: food_resnet18.pth)")
    parser.add_argument("--epochs", type=int, default=10, help="Training passes (default: 10)")
    parser.add_argument("--batch-size", type=int, default=32, help="Images per batch (default: 32)")
    parser.add_argument("--learning-rate", type=float, default=0.001,
                        help="Optimizer learning rate (default: 0.001)")
    parser.add_argument("--workers", type=int, default=0,
                        help="Data loading worker processes; 0 is simplest on Windows")
    return parser.parse_args()


def main():
    args = parse_args()
    train_dir = args.data_dir / "train"
    val_dir = args.data_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise SystemExit(f"Expected both '{train_dir}' and '{val_dir}' folders.")

    # ResNet-18 expects 224x224 RGB images. Training gets mild random variation
    # to help the model handle different photo positions and lighting.
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # ImageFolder discovers class labels from subfolder names. The class order
    # must match between training and validation folders.
    train_data = datasets.ImageFolder(train_dir, transform=train_transform)
    val_data = datasets.ImageFolder(val_dir, transform=val_transform)
    if train_data.classes != val_data.classes:
        raise SystemExit(
            "Train and val must contain the same class subfolders.\n"
            f"Train: {train_data.classes}\nVal: {val_data.classes}"
        )
    if len(train_data.classes) < 2:
        raise SystemExit("Add at least two food class folders to train/ and val/.")

    train_loader = DataLoader(train_data, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_data, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)

    # Use an ImageNet-pretrained ResNet-18, then replace its final layer with
    # one output per food class. Add new classes by adding matching folders.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(train_data.classes))
    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_val_accuracy = 0.0

    print(f"Classes: {train_data.classes}")
    print(f"Device: {device}; train images: {len(train_data)}; val images: {len(val_data)}")

    for epoch in range(args.epochs):
        model.train()
        train_loss_total = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            predictions = model(images)
            loss = loss_fn(predictions, labels)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * images.size(0)

        # Measure validation accuracy without changing model weights.
        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                predicted_labels = model(images).argmax(dim=1)
                correct += (predicted_labels == labels).sum().item()

        average_loss = train_loss_total / len(train_data)
        val_accuracy = correct / len(val_data)
        print(f"Epoch {epoch + 1}/{args.epochs} | "
              f"train loss: {average_loss:.4f} | val accuracy: {val_accuracy:.1%}")

        # Keep the checkpoint with the best validation result.
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": train_data.classes,
                "architecture": "resnet18",
            }, args.output)

    print(f"Best validation accuracy: {best_val_accuracy:.1%}")
    print(f"Best checkpoint saved to: {args.output}")


if __name__ == "__main__":
    main()
