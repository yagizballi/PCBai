from pathlib import Path
import random
import csv



project_dir = Path(__file__).resolve().parent
image_dir = project_dir / "data" / "raw" / "pcb2" / "Data" / "Images"

image_extensions = {".jpg", ".jpeg", ".png"}
images_by_class = {}

for entry in sorted(image_dir.iterdir()):
    if entry.is_dir():
        print("Class found:", entry.name)
        images = []

        for file_path in sorted(entry.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in image_extensions:
                images.append(file_path)

        images_by_class[entry.name] = images
        print(f"{entry.name}: {len(images)}")

rng = random.Random(99)
splits_by_class = {}

for class_name, images in images_by_class.items():
    shuffled = images.copy()
    rng.shuffle(shuffled)

    val_count = round(len(shuffled) * 0.15)
    test_count = round(len(shuffled) * 0.15)
    train_end = len(shuffled) - val_count - test_count
    val_end = train_end + val_count

    splits_by_class[class_name] = {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }

for class_name, groups in splits_by_class.items():
    print(class_name, {name: len(paths) for name, paths in groups.items()})

labels = {"Normal": 0, "Anomaly": 1}

csv_path = project_dir / "data" / "processed" / "pcb2_split.csv"
csv_path.parent.mkdir(parents=True, exist_ok=True)

with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["path", "class_name", "label", "split"])

    for class_name, groups in splits_by_class.items():
        for split_name, image_paths in groups.items():
            for image_path in image_paths:
                relative_path = image_path.relative_to(project_dir).as_posix()
                writer.writerow([relative_path, class_name, labels[class_name], split_name])

print("CSV:", csv_path)