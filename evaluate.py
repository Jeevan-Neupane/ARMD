import os
from pathlib import Path
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, precision_recall_curve, average_precision_score
from dataset import ARMDDataset
from transforms import val_test_transform
from model_def import load_model


def load_config(path: str = "config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()
    data_cfg = cfg.get("datasets", {})
    test_root = data_cfg.get("test", "dataset/test")
    paths_cfg = cfg.get("paths", {})
    checkpoint = paths_cfg.get("checkpoint", "outputs/best_model.pth")
    train_params = cfg.get("training", {})
    batch_size = train_params.get("batch_size", 16)
    num_workers = train_params.get("num_workers", 2)
    model_cfg = cfg.get("model", {})
    model_name = model_cfg.get("name", "efficientnet_b4")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    test_dataset = ARMDDataset(test_root, transform=val_test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = load_model(checkpoint, device, model_name=model_name)

    logits_list = []
    labels_list = []

    loop = tqdm(test_loader, desc="Testing", ncols=100)
    with torch.no_grad():
        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1).float()
            outputs = model(images)
            logits_list.append(outputs.cpu().numpy())
            labels_list.append(labels.cpu().numpy())

    logits = np.concatenate(logits_list).reshape(-1)
    labels = np.concatenate(labels_list).reshape(-1)
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)

    acc = (preds == labels).mean()
    bal_acc = balanced_accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    specificity = recall_score(labels, preds, pos_label=0, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)

    if len(np.unique(labels)) == 2:
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc = auc(fpr, tpr)
        prec_curve, rec_curve, _ = precision_recall_curve(labels, probs)
        avg_prec = average_precision_score(labels, probs)
    else:
        fpr, tpr, roc_auc = [0], [0], 0.0
        prec_curve, rec_curve, avg_prec = [0], [0], 0.0

    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)

    print("\nEvaluation Metrics")
    print(f"accuracy: {acc:.4f}")
    print(f"balanced_accuracy: {bal_acc:.4f}")
    print(f"precision: {precision:.4f}")
    print(f"recall: {recall:.4f}")
    print(f"specificity: {specificity:.4f}")
    print(f"f1: {f1:.4f}")
    print(f"roc_auc: {roc_auc:.4f}")
    print(f"average_precision: {avg_prec:.4f}")
    print(f"confusion_matrix: [[{cm[0,0]} {cm[0,1]}] [{cm[1,0]} {cm[1,1]}]]")
    print(f"tp: {tp} fp: {fp} tn: {tn} fn: {fn}")


if __name__ == "__main__":
    main()
