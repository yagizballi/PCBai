from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.transforms import Normalize

from pcb_dataset import PCBDataset


PROJECT_DIR = Path(__file__).resolve().parent
BASELINE_PATH = PROJECT_DIR / "checkpoints" / "finetune_layer4" /"pcb_resnet18_epoch05.pt"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "finetune_layer4_afterepoch5"
RESULTS_DIR = PROJECT_DIR / "results" / "finetune_layer4_afterepoch5"
FINAL_EPOCH = 10
THRESHOLD = 0.50


def evaluate(model, loader, normalize, device):
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    caught = 0
    missed = 0
    false_alarms = 0
    passed = 0

    with torch.inference_mode():
        for images, targets in loader:
            images = normalize(images.to(device))
            targets = targets.to(device)

            logits = model(images)
            total_loss += loss_fn(logits, targets).item()

            predicted = torch.sigmoid(logits) >= THRESHOLD
            actual = targets.bool()

            caught += (predicted & actual).sum().item()
            missed += (~predicted & actual).sum().item()
            false_alarms += (predicted & ~actual).sum().item()
            passed += (~predicted & ~actual).sum().item()

    recall = caught / (caught + missed)
    specificity = passed / (passed + false_alarms)

    return {
        "loss": total_loss / len(loader.dataset),
        "balanced_accuracy": (recall + specificity) / 2,
        "caught": caught,
        "missed": missed,
        "false_alarms": false_alarms,
        "passed": passed,
    }


def report(epoch, metrics):
    detected = f"{metrics['caught']}/{metrics['caught'] + metrics['missed']}"
    alarms = f"{metrics['false_alarms']}/{metrics['false_alarms'] + metrics['passed']}"

    line = (
        f"Epoch {epoch:02d} | Val loss: {metrics['loss']:.4f} | "
        f"Defects caught: {detected} | False alarms: {alarms} | "
        f"Balanced accuracy: {metrics['balanced_accuracy']:.1%} | "
        f"Threshold: {THRESHOLD:.2f}"
    )
    print(line, flush=True)
    with (RESULTS_DIR / "validation_history.txt").open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def selection_score(metrics):
    return metrics["balanced_accuracy"], -metrics["loss"]


def main():
    device = torch.device("cuda:0")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = PCBDataset(PROJECT_DIR, split="train")
    val_dataset = PCBDataset(PROJECT_DIR, split="val")
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    normalize = Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    labels = train_dataset.records["label"]
    defect_weight = float((labels == 0).sum() / (labels == 1).sum())
    pos_weight = torch.tensor([defect_weight], device=device, dtype=torch.float32)
    train_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    checkpoint = torch.load(BASELINE_PATH, map_location="cpu", weights_only=True)

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint["model_state_dict"])

    model.requires_grad_(False)
    model.layer4.requires_grad_(True)
    model.fc.requires_grad_(True)
    model = model.to(device)

    optimizer = torch.optim.SGD(
        [
            {"params": model.layer4.parameters(), "lr": 0.0001},
            {"params": model.fc.parameters(), "lr": 0.001},
        ]
    )

    best_path = CHECKPOINT_DIR / "pcb_resnet18_best.pt"
    best_metrics = evaluate(model, val_loader, normalize, device)
    best_epoch = checkpoint["epoch"]
    best_checkpoint = checkpoint
    report(best_epoch, best_metrics)

    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(f"Defect loss weight: {defect_weight:.2f}", flush=True)

    for epoch in range(checkpoint["epoch"] + 1, FINAL_EPOCH + 1):
        epoch_path = CHECKPOINT_DIR / f"pcb_resnet18_epoch{epoch:02d}.pt"

        if epoch_path.exists():
            current = torch.load(epoch_path, map_location="cpu", weights_only=True)
            model.load_state_dict(current["model_state_dict"])
            optimizer.load_state_dict(current["optimizer_state_dict"])
            print(f"Loaded: {epoch_path.name}", flush=True)
        else:
            generator = torch.Generator().manual_seed(41 + epoch)
            train_loader = DataLoader(
                train_dataset,
                batch_size=1,
                shuffle=True,
                generator=generator,
            )

            model.eval()
            model.layer4.train()
            model.fc.train()

            for module in model.layer4.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

            running_loss = 0.0
            for step, (images, targets) in enumerate(train_loader, start=1):
                images = normalize(images.to(device))
                targets = targets.to(device)

                optimizer.zero_grad()
                logits = model(images)
                loss = train_loss_fn(logits, targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

                if step % 200 == 0 or step == len(train_loader):
                    print(
                        f"Epoch {epoch:02d} | {step}/{len(train_loader)} PCBs",
                        flush=True,
                    )

            current = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": running_loss / len(train_loader),
                "defect_weight": defect_weight,
            }
            temp_path = epoch_path.with_suffix(".tmp")
            torch.save(current, temp_path)
            temp_path.replace(epoch_path)

        metrics = evaluate(model, val_loader, normalize, device)
        report(epoch, metrics)

        if selection_score(metrics) > selection_score(best_metrics):
            best_metrics = metrics
            best_epoch = epoch

    if best_epoch == checkpoint["epoch"]:
        best_source = BASELINE_PATH
    else:
        best_source = CHECKPOINT_DIR / f"pcb_resnet18_epoch{best_epoch:02d}.pt"
    best_checkpoint = torch.load(best_source, map_location="cpu", weights_only=True)
    best_checkpoint["threshold"] = THRESHOLD
    best_checkpoint["validation"] = best_metrics
    temp_path = best_path.with_suffix(".tmp")
    torch.save(best_checkpoint, temp_path)
    temp_path.replace(best_path)

    print(f"Best epoch: {best_epoch:02d}", flush=True)
    print(f"Saved: {best_path.relative_to(PROJECT_DIR)}", flush=True)


if __name__ == "__main__":
    main()