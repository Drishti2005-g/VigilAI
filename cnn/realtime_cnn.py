import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from pathlib import Path
from collections import deque


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "drowsiness_cnn.pth"

print("Project directory:", PROJECT_DIR)
print("Model path:", MODEL_PATH)
print("Model exists:", MODEL_PATH.exists())


# ============================================================
# 2. CNN MODEL
# ============================================================

class DrowsinessCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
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
        return self.classifier(self.features(x))


# ============================================================
# 3. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# 4. LOAD MODEL
# ============================================================

model = DrowsinessCNN().to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print("CNN model loaded successfully.")


# ============================================================
# 5. TRANSFORMATION
# ============================================================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ============================================================
# 6. CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "DROWSY",
    "NOT DROWSY"
]


# ============================================================
# 7. FACE DETECTOR
# ============================================================

CASCADE_PATH = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

FACE_CASCADE = cv2.CascadeClassifier(CASCADE_PATH)

if FACE_CASCADE.empty():

    print("ERROR: Face detector could not be loaded.")
    print(CASCADE_PATH)
    exit()

print("Face detector loaded successfully.")


# ============================================================
# 8. STABILITY SETTINGS
# ============================================================

# Number of recent predictions remembered
PREDICTION_HISTORY_SIZE = 10

prediction_history = deque(
    maxlen=PREDICTION_HISTORY_SIZE
)

# Minimum confidence required
CONFIDENCE_THRESHOLD = 0.65

# Number of consecutive no-face frames before
# displaying NO FACE DETECTED
NO_FACE_LIMIT = 5

no_face_count = 0


# ============================================================
# 9. START WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")
    exit()

print("\nWebcam started.")
print("Press Q to quit.")


# ============================================================
# 10. REAL-TIME LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("ERROR: Could not read frame.")
        break


    # --------------------------------------------------------
    # FACE DETECTION
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=5,
        minSize=(80, 80)
    )


    # ========================================================
    # NO FACE
    # ========================================================

    if len(faces) == 0:

        no_face_count += 1

        if no_face_count >= NO_FACE_LIMIT:

            prediction_history.clear()

            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 165, 255),
                2
            )

        cv2.imshow(
            "VigilAI - Real-Time Drowsiness Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        continue


    # ========================================================
    # FACE FOUND
    # ========================================================

    no_face_count = 0

    largest_face = max(
        faces,
        key=lambda r: r[2] * r[3]
    )

    x, y, w, h = largest_face


    # Draw face rectangle

    cv2.rectangle(
        frame,
        (x, y),
        (x + w, y + h),
        (255, 255, 0),
        2
    )


    # --------------------------------------------------------
    # FACE CROP
    # --------------------------------------------------------

    face = frame[
        y:y + h,
        x:x + w
    ]

    if face.size == 0:
        continue


    rgb_face = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    image = transform(rgb_face)

    image = image.unsqueeze(0).to(device)


    # --------------------------------------------------------
    # CNN PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            1
        )


    predicted_class = predicted.item()

    confidence_value = confidence.item()


    # ========================================================
    # CONFIDENCE CHECK
    # ========================================================

    if confidence_value < CONFIDENCE_THRESHOLD:

        prediction_history.append(-1)

    else:

        prediction_history.append(
            predicted_class
        )


    # ========================================================
    # STABILIZED PREDICTION
    # ========================================================

    valid_predictions = [
        p for p in prediction_history
        if p != -1
    ]


    if len(valid_predictions) >= 3:

        drowsy_count = valid_predictions.count(0)
        notdrowsy_count = valid_predictions.count(1)

        if drowsy_count > notdrowsy_count:

            final_class = 0

        else:

            final_class = 1

    else:

        final_class = predicted_class


    # ========================================================
    # DISPLAY
    # ========================================================

    if final_class == 0:

        label = (
            f"DROWSY "
            f"{confidence_value * 100:.1f}%"
        )

        text_color = (0, 0, 255)

    else:

        label = (
            f"NOT DROWSY "
            f"{confidence_value * 100:.1f}%"
        )

        text_color = (0, 255, 0)


    cv2.putText(
        frame,
        label,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        text_color,
        2
    )


    # --------------------------------------------------------
    # SHOW
    # --------------------------------------------------------

    cv2.imshow(
        "VigilAI - Real-Time Drowsiness Detection",
        frame
    )


    # --------------------------------------------------------
    # QUIT
    # --------------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# 11. CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print("Webcam closed.")