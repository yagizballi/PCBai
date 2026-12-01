from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.transforms import Normalize

from pcb_dataset import PCBDataset


def main():
    project_dir = Path(__file__).resolve().parent
    checkpoint_dir = project_dir / "checkpoints"
    resume_path = checkpoint_dir / "pcb_resnet18_epoch01.pt"
    device = torch.device("cuda:0")

    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
    previous_epoch = checkpoint["epoch"]
    current_epoch = previous_epoch + 1
    save_path = checkpoint_dir / f"pcb_resnet18_epoch{current_epoch:02d}.pt"

    if save_path.exists():
        raise FileExistsError(f"Checkpoint already exists: {save_path.name}")

    train_dataset = PCBDataset(project_dir, split="train")

    generator = torch.Generator().manual_seed(42 + previous_epoch)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        generator=generator,
    )

    normalize = Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    model.eval()

    optimizer = torch.optim.SGD(model.fc.parameters(), lr=0.001)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    loss_fn = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    processed = 0

    print(f"Loaded: {resume_path.name}")
    print(f"Previous training loss: {checkpoint['train_loss']:.4f}")
    print(f"Epoch {current_epoch} | {len(train_dataset)} training PCBs")

    for images, targets in train_loader:
        images = normalize(images.to(device))
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        processed += batch_size

        if processed % 100 == 0 or processed == len(train_dataset):
            print(
                f"{processed:>3}/{len(train_dataset)} PCBs | "
                f"Mean training loss: {total_loss / processed:.4f}"
            )

    mean_train_loss = total_loss / processed

    torch.save(
        {
            "epoch": current_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": mean_train_loss,
        },
        save_path,
    )

    print(f"Epoch {previous_epoch} training loss: {checkpoint['train_loss']:.4f}")
    print(f"Epoch {current_epoch} training loss: {mean_train_loss:.4f}")
    print(f"Saved: {save_path.relative_to(project_dir)}")


if __name__ == "__main__":
    main()