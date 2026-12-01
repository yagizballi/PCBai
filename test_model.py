from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.transforms import Normalize

from pcb_dataset import PCBDataset


THRESHOLD = 0.830829
CHECKPOINT = Path("checkpoints/finetune_layer4/pcb_resnet18_epoch05.pt")


def main():
    project_dir = Path(__file__).resolve().parent
    device = torch.device("cuda:0")

    test_dataset = PCBDataset(project_dir, split="test")
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    normalize = Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    checkpoint = torch.load(
        project_dir / CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    caught = 0
    missed = 0
    false_alarms = 0
    passed = 0

    with torch.inference_mode():
        for images, targets in test_loader:
            images = normalize(images.to(device))
            defect_score = torch.sigmoid(model(images)).item()

            predicted_defect = defect_score >= THRESHOLD
            actual_defect = targets.item() == 1

            if actual_defect and predicted_defect:
                caught += 1
            elif actual_defect:
                missed += 1
            elif predicted_defect:
                false_alarms += 1
            else:
                passed += 1

    total_defective = caught + missed
    total_healthy = passed + false_alarms

    recall = caught / total_defective
    specificity = passed / total_healthy
    balanced_accuracy = (recall + specificity) / 2
    accuracy = (caught + passed) / len(test_dataset)

    lines = [
        f"Checkpoint: {CHECKPOINT.as_posix()}",
        f"Test PCBs: {len(test_dataset)} | Threshold: {THRESHOLD}",
        "",
        f"Defective PCBs detected: {caught}/{total_defective}",
        f"Defective PCBs missed:   {missed}/{total_defective}",
        f"Healthy PCBs flagged:    {false_alarms}/{total_healthy}",
        f"Healthy PCBs passed:     {passed}/{total_healthy}",
        "",
        f"Defect recall:     {recall:.1%}",
        f"Specificity:       {specificity:.1%}",
        f"Balanced accuracy: {balanced_accuracy:.1%}",
        f"Accuracy:          {accuracy:.1%}",
    ]

    report = "\n".join(lines)
    print(report)

    report_path = project_dir / "results" / "finetune_layer4" / "test_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved: {report_path.relative_to(project_dir)}")


if __name__ == "__main__":
    main()