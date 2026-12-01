from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

project_dir = Path(__file__).resolve().parent
csv_path = project_dir / "data" / "processed" / "pcb2_split.csv"
cards = pd.read_csv(csv_path)

defective_train_cards = cards[
    (cards["split"] == "train") & (cards["label"] == 1)
]

sample = defective_train_cards.iloc[0]
image_path = project_dir / sample["path"]

mask_dir = project_dir / "data" / "raw" / "pcb2" / "Data" / "Masks" / "Anomaly"
mask_path = mask_dir / f"{image_path.stem}.png"

with Image.open(image_path) as photo, Image.open(mask_path) as mask:
    print("Selected:", image_path.name)
    print("Card size:", photo.size)
    print("Mask size:", mask.size)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(photo)
    axes[0].set_title("Defective PCB")

    overlay = photo.convert("RGB")
    overlay.paste((255, 0, 0), mask=mask.convert("L").point(lambda p: 255 if p > 0 else 0))
    axes[1].imshow(overlay)
    axes[1].set_title("Defect location on PCB")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    preview_fig, preview_axes = plt.subplots(2, 2, figsize=(10, 7))

    for row, target_width in enumerate([224, 448]):
        target_height = round(photo.height * target_width / photo.width)
        size = (target_width, target_height)

        small_photo = photo.resize(size, Image.Resampling.LANCZOS)
        small_mask = mask.convert("L").resize(size, Image.Resampling.NEAREST)
        visible_mask = small_mask.point(lambda p: 255 if p > 0 else 0)

        small_overlay = small_photo.convert("RGB")
        small_overlay.paste((255, 0, 0), mask=visible_mask)

        preview_axes[row, 0].imshow(small_photo, interpolation="nearest")
        preview_axes[row, 0].set_title(f"PCB: {target_width} x {target_height}")

        preview_axes[row, 1].imshow(small_overlay, interpolation="nearest")
        preview_axes[row, 1].set_title(f"Defect location: {target_width} x {target_height}")

        for ax in preview_axes[row]:
            ax.axis("off")

    preview_fig.tight_layout()
    plt.show()