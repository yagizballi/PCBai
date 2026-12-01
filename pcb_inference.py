from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18
from torchvision.transforms import Compose, Normalize, ToTensor


PROJECT_DIR = Path(__file__).resolve().parent
MODELS = {
    "FC MODEL": {
        "checkpoint": PROJECT_DIR / "checkpoints" / "pcb_resnet18_best.pt",
        "threshold": 0.766780, #Best threshold value found via check_scores.py
    },
    "FC+LAYER4 MODEL": {
        "checkpoint": PROJECT_DIR / "checkpoints" / "finetune_layer4" / "pcb_resnet18_best.pt",
        "threshold": 0.830829, #Best threshold value found via check_scores.py
    },
    "FC+LAYER4 MODEL (7 Epoch)": {
        "checkpoint": (
            Path(__file__).resolve().parent
            / "checkpoints"
            / "finetune_layer4_afterepoch5"
            / "pcb_resnet18_best.pt"
        ),
        "threshold": 0.462228, #Best threshold value found via check_scores.py
    },
}

DEFAULT_MODEL = "FC+LAYER4 MODEL"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

transform = Compose([
    ToTensor(),
    Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_model(model_name):
    checkpoint_path = MODELS[model_name]["checkpoint"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def inspect_pcb(model, image_path, threshold):
    with Image.open(image_path) as image:
        image_batch = transform(image.convert("RGB")).unsqueeze(0).to(device)

    logit = model(image_batch)
    score = torch.sigmoid(logit).item()
    decision = "REJECT" if score >= threshold else "PASS"
    return score, decision