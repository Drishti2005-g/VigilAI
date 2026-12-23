import cv2
import mediapipe as mp
import math
import time
import numpy as np

import torch
import torch.nn as nn
from torchvision import transforms

from pathlib import Path

from temporal_analysis import TemporalAnalyzer
from fusion_engine import FusionEngine
from alert_system import AlertSystem
from telegram_notifier import update_stage


# ============================================================
# VIGILAI - DRIVER FATIGUE DETECTION
# ============================================================
#
# CAMERA
#   ↓
# MediaPipe Face Landmarks
#   ↓
# EAR + MAR + BLINK + HEAD POSE
#   ↓
# TemporalAnalyzer
#   ↓
# Behavioral Stage ─────────┐
#                            │
# SAME FACE                  ↓
#   ↓                 FusionEngine V2
# NTHU CNN                   ↓
#   ↓                  Final Stage 0–3
# Drowsy probability         ↓
#                         AlertSystem
#                            ↓
#                       Sound + Voice
#
# NO FACE is treated separately from recovery.
# Fusion is paused when the face is unavailable.
#
# ============================================================


# ============================================================
# BASIC GEOMETRY
# ============================================================

def distance(p1, p2):
    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2
    )


# ============================================================
# EAR
# ============================================================

def calculate_ear(landmarks, points):

    p1 = landmarks[points[0]]
    p2 = landmarks[points[1]]
    p3 = landmarks[points[2]]
    p4 = landmarks[points[3]]
    p5 = landmarks[points[4]]
    p6 = landmarks[points[5]]

    vertical_1 = distance(p2, p6)
    vertical_2 = distance(p3, p5)
    horizontal = distance(p1, p4)

    if horizontal <= 1e-6:
        return 0.0

    return (
        (vertical_1 + vertical_2)
        /
        (2.0 * horizontal)
    )


# ============================================================
# MAR
# ============================================================

def calculate_mar(landmarks):

    left = landmarks[61]
    right = landmarks[291]

    top = landmarks[13]
    bottom = landmarks[14]

    vertical = distance(top, bottom)
    horizontal = distance(left, right)

    if horizontal <= 1e-6:
        return 0.0

    return vertical / horizontal


# ============================================================
# HEAD POSE
# ============================================================

def calculate_head_pose(
    landmarks,
    frame_width,
    frame_height
):

    nose = landmarks[1]
    chin = landmarks[152]

    left_eye = landmarks[33]
    right_eye = landmarks[263]

    left_mouth = landmarks[61]
    right_mouth = landmarks[291]

    image_points = np.array(
        [
            [
                nose.x * frame_width,
                nose.y * frame_height
            ],
            [
                chin.x * frame_width,
                chin.y * frame_height
            ],
            [
                left_eye.x * frame_width,
                left_eye.y * frame_height
            ],
            [
                right_eye.x * frame_width,
                right_eye.y * frame_height
            ],
            [
                left_mouth.x * frame_width,
                left_mouth.y * frame_height
            ],
            [
                right_mouth.x * frame_width,
                right_mouth.y * frame_height
            ]
        ],
        dtype=np.float64
    )

    model_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, -63.6, -12.5],
            [-43.3, 32.7, -26.0],
            [43.3, 32.7, -26.0],
            [-28.9, -28.9, -24.1],
            [28.9, -28.9, -24.1]
        ],
        dtype=np.float64
    )

    focal_length = float(frame_width)

    camera_matrix = np.array(
        [
            [
                focal_length,
                0,
                frame_width / 2.0
            ],
            [
                0,
                focal_length,
                frame_height / 2.0
            ],
            [
                0,
                0,
                1
            ]
        ],
        dtype=np.float64
    )

    distortion = np.zeros(
        (4, 1),
        dtype=np.float64
    )

    try:

        success, rotation_vector, translation_vector = (
            cv2.solvePnP(
                model_points,
                image_points,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
        )

    except cv2.error:

        return None

    if not success:
        return None

    try:

        rotation_matrix, _ = cv2.Rodrigues(
            rotation_vector
        )

        angles, _, _, _, _, _ = cv2.RQDecomp3x3(
            rotation_matrix
        )

    except cv2.error:

        return None

    pitch = float(angles[0])
    yaw = float(angles[1])
    roll = float(angles[2])

    return pitch, yaw, roll


# ============================================================
# CNN MODEL
# ============================================================

class DrowsinessCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                128,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                256 * 8 * 8,
                256
            ),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(
                256,
                2
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ============================================================
# CNN CONFIGURATION
# ============================================================

CNN_ENABLED = False

cnn_model = None
cnn_device = None

cnn_transform = transforms.Compose(
    [
        transforms.ToPILImage(),

        transforms.Resize(
            (128, 128)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ]
)


# ============================================================
# FIND MODEL
# ============================================================

current_dir = (
    Path(__file__)
    .resolve()
    .parent
)

possible_model_paths = [

    current_dir /
    "models" /
    "drowsiness_cnn.pth",

    current_dir.parent /
    "models" /
    "drowsiness_cnn.pth"
]

MODEL_PATH = None

for path in possible_model_paths:

    if path.exists():

        MODEL_PATH = path
        break


# ============================================================
# LOAD CNN
# ============================================================

try:

    if MODEL_PATH is None:

        print(
            "\nWARNING: drowsiness_cnn.pth "
            "was not found."
        )

        print(
            "CNN inference disabled."
        )

    else:

        print(
            "\nCNN model found:"
        )

        print(
            MODEL_PATH
        )

        cnn_device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        cnn_model = DrowsinessCNN().to(
            cnn_device
        )

        cnn_model.load_state_dict(
            torch.load(
                MODEL_PATH,
                map_location=cnn_device
            )
        )

        cnn_model.eval()

        CNN_ENABLED = True

        print(
            "CNN model loaded successfully."
        )

        print(
            "CNN device:",
            cnn_device
        )

except Exception as error:

    CNN_ENABLED = False
    cnn_model = None

    print(
        "\nWARNING: CNN could not be loaded."
    )

    print(
        "Reason:",
        error
    )

    print(
        "Behavioral detection will continue."
    )


# ============================================================
# CNN PREDICTION
# ============================================================

def predict_cnn(face_bgr):

    if not CNN_ENABLED:
        return None, None, None

    if face_bgr is None:
        return None, None, None

    if face_bgr.size == 0:
        return None, None, None

    try:

        rgb_face = cv2.cvtColor(
            face_bgr,
            cv2.COLOR_BGR2RGB
        )

        image = cnn_transform(
            rgb_face
        )

        image = image.unsqueeze(
            0
        ).to(
            cnn_device
        )

        with torch.inference_mode():

            outputs = cnn_model(
                image
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

        drowsy_probability = float(
            probabilities[0].item()
        )

        not_drowsy_probability = float(
            probabilities[1].item()
        )

        predicted_class = int(
            torch.argmax(
                probabilities
            ).item()
        )

        return (
            drowsy_probability,
            not_drowsy_probability,
            predicted_class
        )

    except Exception as error:

        print(
            "\nCNN inference warning:",
            error
        )

        return None, None, None


# ============================================================
# MEDIAPIPE
# ============================================================

model_path = "models/face_landmarker.task"

BaseOptions = mp.tasks.BaseOptions

FaceLandmarker = (
    mp.tasks.vision.FaceLandmarker
)

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)

RunningMode = (
    mp.tasks.vision.RunningMode
)


options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=model_path
    ),

    running_mode=RunningMode.VIDEO,

    num_faces=1
)


# ============================================================
# THRESHOLDS
# ============================================================

EAR_THRESHOLD = 0.25

MAR_THRESHOLD = 0.55

BLINK_MIN_DURATION = 0.08

BLINK_MAX_DURATION = 0.50

DROWSY_EYE_CLOSED_TIME = 1.50


# ============================================================
# NO-FACE SETTINGS
# ============================================================

# A short loss of the face should NOT immediately
# produce a warning.

NO_FACE_WARNING_SECONDS = 2.0

no_face_start = None

driver_not_detected = False


# ============================================================
# STATE
# ============================================================

eye_closed_start = None

blink_count = 0


# ============================================================
# TEMPORAL ANALYZER
# ============================================================

temporal_analyzer = TemporalAnalyzer(

    window_seconds=5.0,

    ear_threshold=EAR_THRESHOLD,

    mar_threshold=MAR_THRESHOLD,

    prolonged_eye_seconds=(
        DROWSY_EYE_CLOSED_TIME
    ),

    yawn_min_seconds=0.8,

    excessive_blinks_per_window=12,

    head_tilt_min_seconds=1.0,

    stage_hold_seconds=0.5
)


# ============================================================
# FUSION ENGINE
# ============================================================
#
# Combines the live CNN drowsiness probability with the
# TemporalAnalyzer behavioral stage before the result reaches
# the AlertSystem.
#
# ============================================================

fusion_engine = FusionEngine()


# ============================================================
# ALERT SYSTEM
# ============================================================

alert_system = AlertSystem()


# ============================================================
# CNN DISPLAY STATE
# ============================================================

cnn_drowsy_probability = None

cnn_not_drowsy_probability = None

cnn_predicted_class = None

# CNN doesn't need to run on every single frame.

CNN_INTERVAL = 3

cnn_frame_counter = 0


# ============================================================
# TIMESTAMP
# ============================================================

start_time = time.perf_counter()


# ============================================================
# MAIN APPLICATION
# ============================================================

with FaceLandmarker.create_from_options(
    options
) as landmarker:

    cap = cv2.VideoCapture(0)

    # --------------------------------------------------------
    # CAMERA CHECK
    # --------------------------------------------------------

    if not cap.isOpened():

        print(
            "ERROR: Could not open webcam."
        )

        alert_system.shutdown()

        raise SystemExit

    print("--------------------------------------")
    print("VigilAI started successfully")
    print("--------------------------------------")
    print("Behavioral analysis active")

    if CNN_ENABLED:

        print(
            "NTHU CNN inference active"
        )

    else:

        print(
            "NTHU CNN inference unavailable"
        )

    print(
        "No-face monitoring active"
    )

    print("Press Q to exit")
    print("--------------------------------------")

    # ========================================================
    # MAIN LOOP
    # ========================================================

    while True:

        # ----------------------------------------------------
        # READ FRAME
        # ----------------------------------------------------

        ret, frame = cap.read()

        if not ret:

            print(
                "ERROR: Could not read webcam frame."
            )

            break

        # ----------------------------------------------------
        # MIRROR CAMERA
        # ----------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )

        frame_height, frame_width = (
            frame.shape[:2]
        )

        # ----------------------------------------------------
        # RGB
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=(
                mp.ImageFormat.SRGB
            ),
            data=rgb_frame
        )

        # ----------------------------------------------------
        # TIMESTAMP
        # ----------------------------------------------------

        timestamp_ms = int(
            (
                time.perf_counter()
                -
                start_time
            )
            *
            1000
        )

        # ----------------------------------------------------
        # FACE LANDMARK DETECTION
        # ----------------------------------------------------

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # ----------------------------------------------------
        # DEFAULTS
        # ----------------------------------------------------

        blink_detected = False

        eye_closed_duration = 0.0

        # ====================================================
        # FACE FOUND
        # ====================================================

        if result.face_landmarks:

            # ------------------------------------------------
            # FACE RETURNED
            # ------------------------------------------------

            if driver_not_detected:

                print(
                    "\nFace detected again."
                )

                print(
                    "Resuming driver monitoring."
                )

                driver_not_detected = False

            # Reset no-face timer
            no_face_start = None

            landmarks = (
                result.face_landmarks[0]
            )

            # ------------------------------------------------
            # EYE LANDMARKS
            # ------------------------------------------------

            left_eye = [
                33,
                160,
                158,
                133,
                153,
                144
            ]

            right_eye = [
                362,
                385,
                387,
                263,
                373,
                380
            ]

            # ------------------------------------------------
            # EAR
            # ------------------------------------------------

            left_ear = calculate_ear(
                landmarks,
                left_eye
            )

            right_ear = calculate_ear(
                landmarks,
                right_eye
            )

            ear = (
                left_ear
                +
                right_ear
            ) / 2.0

            # ------------------------------------------------
            # MAR
            # ------------------------------------------------

            mar = calculate_mar(
                landmarks
            )

            # ------------------------------------------------
            # HEAD POSE
            # ------------------------------------------------

            head_pose = calculate_head_pose(
                landmarks,
                frame_width,
                frame_height
            )

            if head_pose is None:

                head_pitch = None
                head_yaw = None
                head_roll = None

            else:

                (
                    head_pitch,
                    head_yaw,
                    head_roll
                ) = head_pose

            # =================================================
            # CNN FACE CROP
            # =================================================

            if CNN_ENABLED:

                landmark_x = [
                    landmark.x * frame_width
                    for landmark in landmarks
                ]

                landmark_y = [
                    landmark.y * frame_height
                    for landmark in landmarks
                ]

                x_min = max(
                    0,
                    int(min(landmark_x))
                )

                x_max = min(
                    frame_width,
                    int(max(landmark_x))
                )

                y_min = max(
                    0,
                    int(min(landmark_y))
                )

                y_max = min(
                    frame_height,
                    int(max(landmark_y))
                )

                face_width = (
                    x_max - x_min
                )

                face_height = (
                    y_max - y_min
                )

                if (
                    face_width > 20
                    and
                    face_height > 20
                ):

                    padding_x = int(
                        face_width * 0.15
                    )

                    padding_y = int(
                        face_height * 0.15
                    )

                    crop_x1 = max(
                        0,
                        x_min - padding_x
                    )

                    crop_y1 = max(
                        0,
                        y_min - padding_y
                    )

                    crop_x2 = min(
                        frame_width,
                        x_max + padding_x
                    )

                    crop_y2 = min(
                        frame_height,
                        y_max + padding_y
                    )

                    cnn_face = frame[
                        crop_y1:crop_y2,
                        crop_x1:crop_x2
                    ]

                    cnn_frame_counter += 1

                    if (
                        cnn_frame_counter
                        %
                        CNN_INTERVAL
                        ==
                        0
                    ):

                        (
                            cnn_drowsy_probability,
                            cnn_not_drowsy_probability,
                            cnn_predicted_class
                        ) = predict_cnn(
                            cnn_face
                        )

            # =================================================
            # EYE STATE
            # =================================================

            eye_state = (
                "CLOSED"
                if ear < EAR_THRESHOLD
                else "OPEN"
            )

            # =================================================
            # MOUTH STATE
            # =================================================

            mouth_state = (
                "OPEN"
                if mar > MAR_THRESHOLD
                else "NORMAL"
            )

            # =================================================
            # BLINK / EYE CLOSURE
            # =================================================

            current_time = (
                time.perf_counter()
            )

            if eye_state == "CLOSED":

                if eye_closed_start is None:

                    eye_closed_start = (
                        current_time
                    )

                eye_closed_duration = (
                    current_time
                    -
                    eye_closed_start
                )

            else:

                if eye_closed_start is not None:

                    eye_closed_duration = (
                        current_time
                        -
                        eye_closed_start
                    )

                    if (
                        BLINK_MIN_DURATION
                        <=
                        eye_closed_duration
                        <=
                        BLINK_MAX_DURATION
                    ):

                        blink_count += 1

                        blink_detected = True

                    eye_closed_start = None

                else:

                    eye_closed_duration = 0.0

            # =================================================
            # PROLONGED EYE CLOSURE
            # =================================================

            prolonged_closure = (
                eye_closed_duration
                >=
                DROWSY_EYE_CLOSED_TIME
            )

            # =================================================
            # TEMPORAL ANALYSIS
            # =================================================

            temporal_result = (
                temporal_analyzer.update(

                    now=current_time,

                    ear=ear,

                    mar=mar,

                    blink_detected=(
                        blink_detected
                    ),

                    head_pitch=(
                        head_pitch
                    ),

                    head_yaw=(
                        head_yaw
                    ),

                    head_roll=(
                        head_roll
                    )
                )
            )

            # =================================================
            # FUSION ENGINE
            # =================================================
            #
            # Combine the CNN evidence with the temporally
            # stabilized behavioral stage. The FusionEngine
            # performs weighted fusion, anti-spike protection,
            # confirmation and recovery logic.
            #
            # If the CNN is unavailable, FusionEngine V2 falls
            # back to the behavioral evidence.
            #
            # =================================================

            fusion_result = fusion_engine.update(
                cnn_drowsy_probability=
                    cnn_drowsy_probability,

                behavioral_stage=
                    temporal_result.alert_stage,

                face_detected=True
            )


            # Only the final fused stage controls alerts.
            alert_system.update(
                fusion_result.final_stage
            )


            update_stage(
                fusion_result.final_stage
            )


            # =================================================
            # DISPLAY EAR / MAR
            # =================================================

            cv2.putText(
                frame,
                f"EAR: {ear:.3f}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"MAR: {mar:.3f}",
                (30, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Eyes: {eye_state}",
                (30, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Mouth: {mouth_state}",
                (30, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Blinks: {blink_count}",
                (30, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                (
                    f"Eye Closed: "
                    f"{eye_closed_duration:.2f}s"
                ),
                (30, 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            # =================================================
            # HEAD POSE DISPLAY
            # =================================================

            pitch_text = (
                f"{head_pitch:.1f}"
                if head_pitch is not None
                else "N/A"
            )

            yaw_text = (
                f"{head_yaw:.1f}"
                if head_yaw is not None
                else "N/A"
            )

            roll_text = (
                f"{head_roll:.1f}"
                if head_roll is not None
                else "N/A"
            )

            cv2.putText(
                frame,
                f"Pitch: {pitch_text}",
                (30, 255),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Yaw: {yaw_text}",
                (200, 255),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Roll: {roll_text}",
                (350, 255),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # =================================================
            # TEMPORAL RESULT
            # =================================================

            cv2.putText(
                frame,
                (
                    f"Behavior Score: "
                    f"{temporal_result.drowsiness_score}"
                ),
                (30, 300),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                (
                    f"Behavior Stage: "
                    f"{temporal_result.alert_stage}"
                ),
                (30, 335),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                temporal_result.alert_text,
                (30, 375),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 165, 255),
                2
            )

            # =================================================
            # FUSED RESULT
            # =================================================

            cv2.putText(
                frame,
                f"Fused Risk: {fusion_result.risk_score:.1f}%",
                (360, 300),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Final Stage: {fusion_result.final_stage}",
                (360, 335),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2
            )

            # =================================================
            # CNN RESULT
            # =================================================

            if (
                cnn_drowsy_probability
                is not None
            ):

                drowsy_percent = (
                    cnn_drowsy_probability
                    *
                    100
                )

                not_drowsy_percent = (
                    cnn_not_drowsy_probability
                    *
                    100
                )

                if (
                    cnn_predicted_class
                    == 0
                ):

                    cnn_text = (
                        f"CNN: DROWSY "
                        f"{drowsy_percent:.1f}%"
                    )

                    cnn_color = (
                        0,
                        0,
                        255
                    )

                else:

                    cnn_text = (
                        f"CNN: NOT DROWSY "
                        f"{not_drowsy_percent:.1f}%"
                    )

                    cnn_color = (
                        0,
                        255,
                        0
                    )

                cv2.putText(
                    frame,
                    cnn_text,
                    (30, 415),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    cnn_color,
                    2
                )

            elif CNN_ENABLED:

                cv2.putText(
                    frame,
                    "CNN: Initializing...",
                    (30, 415),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (255, 255, 255),
                    2
                )

            # =================================================
            # BEHAVIORAL CUES
            # =================================================

            cue_y = 455

            if temporal_result.head_tilt_detected:

                cv2.putText(
                    frame,
                    "HEAD POSE CUE",
                    (30, cue_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2
                )

                cue_y += 30

            if temporal_result.yawn_detected:

                cv2.putText(
                    frame,
                    "YAWN DETECTED",
                    (30, cue_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2
                )

                cue_y += 30

            if temporal_result.excessive_blinks:

                cv2.putText(
                    frame,
                    "EXCESSIVE BLINKS",
                    (30, cue_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2
                )

                cue_y += 30

            if prolonged_closure:

                cv2.putText(
                    frame,
                    "PROLONGED EYE CLOSURE",
                    (30, cue_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2
                )

            # =================================================
            # LANDMARK DISPLAY
            # =================================================

            selected_points = (
                left_eye
                +
                right_eye
                +
                [
                    61,
                    291,
                    13,
                    14
                ]
            )

            for index in selected_points:

                landmark = landmarks[index]

                x = int(
                    landmark.x
                    *
                    frame_width
                )

                y = int(
                    landmark.y
                    *
                    frame_height
                )

                cv2.circle(
                    frame,
                    (x, y),
                    3,
                    (0, 255, 255),
                    -1
                )

        # ====================================================
        # NO FACE
        # ====================================================

        else:

            current_time = (
                time.perf_counter()
            )

            # ------------------------------------------------
            # Start timer
            # ------------------------------------------------

            if no_face_start is None:

                no_face_start = (
                    current_time
                )

            no_face_duration = (
                current_time
                -
                no_face_start
            )

            # ------------------------------------------------
            # Clear CNN output
            # ------------------------------------------------

            cnn_drowsy_probability = None

            cnn_not_drowsy_probability = None

            cnn_predicted_class = None

            # ------------------------------------------------
            # Reset temporary eye timer
            # ------------------------------------------------

            eye_closed_start = None

            # ------------------------------------------------
            # Brief face loss
            # ------------------------------------------------

            if (
                no_face_duration
                <
                NO_FACE_WARNING_SECONDS
            ):

                cv2.putText(
                    frame,
                    "FACE TEMPORARILY LOST",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 165, 255),
                    2
                )

                cv2.putText(
                    frame,
                    (
                        f"Face absent: "
                        f"{no_face_duration:.1f}s"
                    ),
                    (30, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (0, 165, 255),
                    2
                )

            # ------------------------------------------------
            # Sustained face loss
            # ------------------------------------------------

            else:

                driver_not_detected = True

                cv2.putText(
                    frame,
                    "DRIVER NOT DETECTED",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    (
                        f"Face absent: "
                        f"{no_face_duration:.1f}s"
                    ),
                    (30, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Please return to camera view",
                    (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2
                )

            # ------------------------------------------------
            # IMPORTANT:
            #
            # DO NOT call:
            #
            # alert_system.update(0)
            #
            # here.
            #
            # No face ≠ driver recovered.
            # ------------------------------------------------

        # ====================================================
        # SHOW WINDOW
        # ====================================================

        cv2.imshow(
            "VigilAI - Behavioral + CNN Analysis",
            frame
        )

        # ====================================================
        # QUIT
        # ====================================================

        if (
            cv2.waitKey(1) & 0xFF
            ==
            ord("q")
        ):

            break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

alert_system.shutdown()


print("--------------------------------------")
print("VigilAI stopped.")
print(
    f"Total valid blinks detected: "
    f"{blink_count}"
)
print("--------------------------------------")