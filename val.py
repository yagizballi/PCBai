from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.transforms import Normalize

from pcb_dataset import PCBDataset


def main():
    project_dir = Path(__file__).resolve().parent
    checkpoint_path = project_dir / "checkpoints" / "pcb_resnet18_epoch02.pt"
    device = torch.device("cuda:0")
    threshold = 0.50

    val_dataset = PCBDataset(project_dir, split="val")
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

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

    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    defect_scores = []
    healthy_scores = []
    report_lines = []

    def report(text=""):
        print(text)
        report_lines.append(text)

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    report(f"Validation run: {timestamp}")
    report(f"Checkpoint: {checkpoint_path.name} | Epoch: {checkpoint['epoch']}")
    report(f"Evaluating {len(val_dataset)} validation PCBs | Threshold: {threshold:.2f}")

    with torch.inference_mode():
        for images, targets in val_loader:
            images = normalize(images.to(device))
            targets = targets.to(device)

            logits = model(images)
            total_loss += loss_fn(logits, targets).item()
            defect_score = torch.sigmoid(logits).item()

            if targets.item() == 1:
                defect_scores.append(defect_score)
            else:
                healthy_scores.append(defect_score)

    defective_count = len(defect_scores)
    healthy_count = len(healthy_scores)
    total_count = defective_count + healthy_count

    true_positive = sum(score >= threshold for score in defect_scores)
    false_positive = sum(score >= threshold for score in healthy_scores)
    false_negative = defective_count - true_positive
    true_negative = healthy_count - false_positive

    report()
    report(f"Defective PCBs detected: {true_positive}/{defective_count}")
    report(f"Defective PCBs missed:   {false_negative}/{defective_count}")
    report(f"Healthy PCBs flagged:    {false_positive}/{healthy_count}")
    report(f"Healthy PCBs passed:     {true_negative}/{healthy_count}")
    report()
    report(f"Accuracy:        {(true_positive + true_negative) / total_count:.1%}")
    report(f"Validation loss: {total_loss / total_count:.4f}")

    report()
    report(f"{'Threshold':>9}  {'Defects caught':>15}  {'False alarms':>15}") #Caught counts correctly detected defects. False alarms count healthy PCBs flagged as defective.

    for cutoff in (0.50, 0.30, 0.20, 0.10, 0.05):
        caught = sum(score >= cutoff for score in defect_scores)
        alarms = sum(score >= cutoff for score in healthy_scores)

        report(
            f"{cutoff:>9.2f}  "
            f"{caught:>10}/{defective_count:<4}  "
            f"{alarms:>10}/{healthy_count:<4}"
        )

    results_dir = project_dir / "results"
    results_dir.mkdir(exist_ok=True)
    history_path = results_dir / "validation_history.txt"

    with history_path.open("a", encoding="utf-8") as history_file:
        history_file.write("\n".join(report_lines) + "\n\n")

    print(f"Results saved to: {history_path.relative_to(project_dir)}")


if __name__ == "__main__":
    main()