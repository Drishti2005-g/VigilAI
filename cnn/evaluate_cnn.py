import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "raw" / "Multi class" / "train"
MODEL_PATH = PROJECT_DIR / "models" / "drowsiness_cnn.pth"

print("Project directory:", PROJECT_DIR)
print("Dataset directory:", DATA_DIR)
print("Model path:", MODEL_PATH)


# ============================================================
# 2. IMAGE TRANSFORMATIONS
#    SAME AS TRAINING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ============================================================
# 3. LOAD DATASET
# ============================================================

dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=transform
)

print("\nClasses:", dataset.classes)
print("Class mapping:", dataset.class_to_idx)
print("Total images:", len(dataset))


# ============================================================
# 4. SAME 80/20 SPLIT USED DURING TRAINING
# ============================================================

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ============================================================
# 5. VALIDATION DATA LOADER
# ============================================================

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 6. CNN MODEL
#    EXACT SAME ARCHITECTURE AS TRAINING
# ============================================================

class DrowsinessCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 8 * 8, 256),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# 7. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDevice:", device)


# ============================================================
# 8. CREATE MODEL
# ============================================================

model = DrowsinessCNN().to(device)


# ============================================================
# 9. LOAD TRAINED MODEL
# ============================================================

if not MODEL_PATH.exists():

    print("\nERROR: Model file not found!")
    print("Expected model at:")
    print(MODEL_PATH)
    raise FileNotFoundError(MODEL_PATH)


model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print("\nTrained model loaded successfully.")


# ============================================================
# 10. EVALUATION
# ============================================================

all_labels = []
all_predictions = []

print("\nStarting evaluation...\n")

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


# ============================================================
# 11. CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)


# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

print("\n==============================================")
print("          MODEL EVALUATION RESULTS")
print("==============================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

print("==============================================")


# ============================================================
# 13. CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=dataset.classes,
        zero_division=0
    )
)


# ============================================================
# 14. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# 15. PLOT CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(7, 6))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title("Drowsiness CNN - Confusion Matrix")
plt.colorbar()

class_names = dataset.classes

plt.xticks(
    range(len(class_names)),
    class_names,
    rotation=45
)

plt.yticks(
    range(len(class_names)),
    class_names
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")


# Display numbers inside matrix

for i in range(len(class_names)):

    for j in range(len(class_names)):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.tight_layout()


# ============================================================
# 16. SAVE CONFUSION MATRIX
# ============================================================

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CONFUSION_PATH = RESULTS_DIR / "confusion_matrix.png"

plt.savefig(
    CONFUSION_PATH,
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion matrix saved at:")
print(CONFUSION_PATH)

plt.show()


# ============================================================
# 17. FINAL MESSAGE
# ============================================================

print("\n==============================================")
print("          EVALUATION COMPLETE")
print("==============================================")