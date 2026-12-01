from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.transforms import Normalize

from pcb_dataset import PCBDataset


def main():
    project_dir = Path(__file__).resolve().parent
    checkpoint_path = (
        project_dir / "checkpoints" / "finetune_layer4_afterepoch5" / "pcb_resnet18_best.pt"
    )
    device = torch.device("cuda:0")

    dataset = PCBDataset(project_dir, split="val")
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    normalize = Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    labels = []
    scores = []

    with torch.inference_mode():
        for images, targets in loader:
            images = normalize(images.to(device))
            score = torch.sigmoid(model(images)).item()
            scores.append(score)
            labels.append(int(targets.item()))

    labels = np.asarray(labels)
    scores = np.asarray(scores)

    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    balanced_accuracy = (tpr + 1 - fpr) / 2
    best_index = int(np.argmax(balanced_accuracy))
    best_threshold = thresholds[best_index]

    lines = [
        f"Checkpoint: {checkpoint_path.relative_to(project_dir)}",
        f"Selected epoch: {checkpoint['epoch']}",
        f"Validation ROC-AUC: {roc_auc_score(labels, scores):.3f}",
        "",
        f"{'Threshold':>12}  {'Caught':>8}  {'False alarms':>13}  {'Balanced accuracy':>18}",
    ]

    for threshold in (0.50, best_threshold):
        predicted = scores >= threshold
        caught = int(np.sum(predicted & (labels == 1)))
        alarms = int(np.sum(predicted & (labels == 0)))
        defects = int(np.sum(labels == 1))
        healthy = int(np.sum(labels == 0))
        balanced = (caught / defects + 1 - alarms / healthy) / 2

        lines.append(
            f"{threshold:>12.6f}  {f'{caught}/{defects}':>8}  "
            f"{f'{alarms}/{healthy}':>13}  {balanced:>18.1%}"
        )

    report = "\n".join(lines)
    print(report)

    output_path = (
        project_dir / "results" / "finetune_layer4_afterepoch5"
        / f"score_analysis_epoch{checkpoint['epoch']:02d}.txt"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()