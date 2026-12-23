🚗 VigilAI: Real-Time Fatigue Detection & Alert System






VigilAI is a modular, real-time driver fatigue detection and emergency alert system built with Computer Vision, Deep Learning, and Temporal Behavioral Analysis. Unlike single-frame detectors that trigger false alarms during normal blinks or quick mirror checks, VigilAI fuses facial landmark dynamics with a custom PyTorch CNN trained on the NTHU-DDD dataset over a 5-second sliding window to classify driver fatigue across four progressive severity stages.

✨ Key Features

• Multi-Cue Behavioral Tracking: Uses MediaPipe Face Mesh and OpenCV to compute real-time Eye Aspect Ratio (EAR < 0.25), Mouth Aspect Ratio (MAR > 0.55), blink frequency, prolonged eye closure, and head tilt duration.
• Custom PyTorch CNN (NTHU-DDD Dataset): 4-block convolutional architecture (32 → 64 → 128 → 256 filters) trained on 128×128 facial crops from the NTHU Driver Drowsiness Detection (NTHU-DDD) dataset (~99.03% accuracy across 13,276 test samples), optimized to run every 3rd frame for smooth real-time CPU execution.
• Weighted Fusion Engine (40:60): Blends 40% CNN probability with 60% temporal behavioral scoring, guarded by anti-spike protection (4 consecutive confirmations to escalate a stage, 5 normal frames to recover).
• 4-Stage Progressive Escalation:
	• Stage 0 (Normal / Recovery): Baseline monitoring with live HUD telemetry.
	• Stage 1 (Initial Warning): Early drowsiness cues trigger gentle audio + voice reminders.
	• Stage 2 (Moderate Warning): Persistent fatigue triggers firm visual, sound, and spoken alerts.
	• Stage 3 (Critical Alert): Critical alarm + automated Telegram emergency dispatch.
• Live GPS Emergency Dispatch: A Flask location server exposed securely via Cloudflare Quick Tunnel receives live GPS coordinates from a mobile browser (authenticated via access key) and embeds a Google Maps link into the Stage 3 Telegram alert without blocking alerts if GPS is offline.

## 📂 Project Structure

* **`cnn/`** — Custom PyTorch CNN training, evaluation, and dataset utilities
  * `analysis.py` — Dataset distribution and image format verification
  * `dataset_loader.py` — `ImageFolder` preprocessing and class mapping
  * `drowsiness_cnn.py` — 4-block convolutional network architecture
  * `evaluate_cnn.py` — Validation metrics and confusion matrix generator
  * `realtime_cnn.py` — Standalone CNN webcam verification script
  * `train_cnn.py` — Training pipeline (`80:20` split, Adam optimizer, `lr=0.001`)
* **`models/`** — Saved model weights and MediaPipe task assets
  * `drowsiness_cnn.pth` — Trained PyTorch CNN weights (NTHU-DDD)
  * `face_landmarker.task` — MediaPipe facial landmark model
* **`results/`**
  * `confusion_matrix.png` — Evaluation matrix on NTHU-DDD validation split
* **`sounds/`** — Stage-specific audio alerts (`stage1_warning.wav`, `stage2_warning.wav`, `stage3_warning.wav`, `recovery.wav`)
* **Core Application Modules**
  * `fatigue_detection.py` — Main real-time orchestration and HUD pipeline
  * `temporal_analysis.py` — 5-second sliding window behavioral tracker
  * `fusion_engine.py` — 40:60 weighted fusion and anti-spike validation
  * `alert_system.py` — Multi-threaded visual, audio, and voice alert manager
  * `location_server.py` — Flask GPS endpoint with access-key authentication
  * `telegram_notifier.py` — Telegram Bot API emergency dispatcher
  * `requirements.txt` — Python dependencies

🚀 Complete Setup & Demonstration Guide


1. Installation

git clone https://github.com/Drishti2005-g/VigilAI.git
cd VigilAI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Use code with caution.

2. Run the 3-Terminal Live Location & Detection Pipeline


Terminal 1 — Start the Flask GPS Location Server

.venv\Scripts\activate
set "LOCATION_ACCESS_KEY=your_secret_access_key"
python location_server.py
Use code with caution.

Terminal 2 — Expose Server via Cloudflare Quick Tunnel

.venv\Scripts\activate
cloudflared tunnel --url http://127.0.0.1:5000
Use code with caution.
Copy the generated https://<random-subdomain>.trycloudflare.com URL and open your private location-sharing link on your mobile browser (granting precise GPS permission).

Terminal 3 — Test Telegram Alert & Launch VigilAI

.venv\Scripts\activate
set "TELEGRAM_BOT_TOKEN=your_telegram_bot_token"
set "TELEGRAM_CHAT_ID=your_telegram_group_chat_id"
set "LOCATION_ACCESS_KEY=your_secret_access_key"
set "LOCATION_SERVER_URL=https://your-tunnel-url.trycloudflare.com"

# Optional: Verify Telegram + live GPS retrieval before running camera feed
python telegram_notifier.py

# Launch real-time driver fatigue monitoring
python fatigue_detection.py

📊 Evaluation & Results

• Dataset: Trained and evaluated on the NTHU-DDD dataset (80:20 train/validation split, 128×128 input resolution, Adam optimizer, lr=0.001).
• CNN Classification Performance: Out of 13,276 evaluated samples, 7,112 Drowsy and 6,035 Not-Drowsy frames were accurately classified (~99.03% accuracy).