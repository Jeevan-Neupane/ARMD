import os
from pathlib import Path
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import ARMDDataset, count_class_images
from transforms import train_transform, val_test_transform
from model_def import create_model


def load_config(path: str = "config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def train_one_epoch(model, loader, optimizer, criterion, device, dataset_len):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    loop = tqdm(loader, desc="train")
    for images, labels in loop:
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1).float()
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        preds = (torch.sigmoid(outputs) > 0.5).float()
        loss_sum += loss.item() * images.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        loop.set_postfix(loss=loss.item())
    return loss_sum / dataset_len, correct / total if total else 0

def validate(model, loader, criterion, device, dataset_len):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    loop = tqdm(loader, desc="val")
    with torch.no_grad():
        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1).float()
            outputs = model(images)
            loss = criterion(outputs, labels)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            loss_sum += loss.item() * images.size(0)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            loop.set_postfix(loss=loss.item())
    return loss_sum / dataset_len, correct / total if total else 0


def main():
    cfg = load_config()
    data_cfg = cfg.get("datasets", {})
    train_root = data_cfg.get("train", "dataset/train")
    val_root = data_cfg.get("val", "dataset/val")
    out_dir = cfg.get("paths", {}).get("output_dir", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    train_params = cfg.get("training", {})
    batch_size = train_params.get("batch_size", 16)
    epochs = train_params.get("epochs", 50)
    patience = train_params.get("patience", 8)
    lr = train_params.get("lr", 1e-4)
    num_workers = train_params.get("num_workers", 2)

    model_cfg = cfg.get("model", {})
    model_name = model_cfg.get("name", "efficientnet_b4")
    pretrained = bool(model_cfg.get("pretrained", True))

    count_amd, count_non_amd = count_class_images(train_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = ARMDDataset(train_root, transform=train_transform)
    val_dataset = ARMDDataset(val_root, transform=val_test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    pos_weight = torch.tensor([count_non_amd / count_amd], device=device) if count_amd else torch.tensor([1.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = create_model(model_name, pretrained=pretrained)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    early_stop_counter = 0

    for epoch in range(epochs):
        print(f"\n===== Epoch {epoch+1}/{epochs} =====")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, len(train_dataset))
        val_loss, val_acc = validate(model, val_loader, criterion, device, len(val_dataset))
        print(f"train loss {train_loss:.4f} acc {train_acc:.4f}")
        print(f"val   loss {val_loss:.4f} acc {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            early_stop_counter = 0
            ckpt_path = Path(out_dir) / "best_model.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved best model to {ckpt_path}")
        else:
            early_stop_counter += 1
            print(f"No improvement. Early Stop Counter: {early_stop_counter}/{patience}")

        if early_stop_counter >= patience:
            print("\nEarly stopping activated")
            break

    print("done")


if __name__ == "__main__":
    main()
