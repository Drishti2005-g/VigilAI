from pathlib import Path
from torchvision import datasets, transforms

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Dataset directory
DATA_DIR = PROJECT_DIR / "data" / "raw" / "Multi class" / "train"

# Basic image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Load dataset
dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=transform
)

print("DATASET LOADED SUCCESSFULLY")
print("Dataset path:", DATA_DIR)
print("Classes:", dataset.classes)
print("Class mapping:", dataset.class_to_idx)
print("Total images:", len(dataset))

# Count images per class
class_counts = [0] * len(dataset.classes)

for _, label in dataset.samples:
    class_counts[label] += 1

for class_name, count in zip(dataset.classes, class_counts):
    print(f"{class_name}: {count}")