from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw" / "Multi class" / "Train"

print("Project directory:", PROJECT_DIR)
print("Dataset directory:", DATA_DIR)
print("Dataset exists:", DATA_DIR.exists())

# Image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Find images recursively
drowsy_images = []
notdrowsy_images = []

for file in DATA_DIR.rglob("*"):
    if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
        parts = [part.lower() for part in file.parts]

        if "drowsy" in parts:
            drowsy_images.append(file)

        elif "notdrowsy" in parts:
            notdrowsy_images.append(file)

print("\nDataset check")
print("-------------------------")
print("Drowsy images:", len(drowsy_images))
print("Not-drowsy images:", len(notdrowsy_images))
print("Total images:", len(drowsy_images) + len(notdrowsy_images))