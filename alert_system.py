from pathlib import Path
import threading
import time
import winsound
import pyttsx3


class AlertSystem:
    """
    VigilAI Intelligent Alert System

    Stages:
        0 = SAFE / NORMAL
        1 = WARNING
        2 = HIGH RISK
        3 = CRITICAL

    Features:
        - Repeating alerts
        - Different sound for each stage
        - Voice command after sound
        - Escalation
        - Cooldown / repeat intervals
        - Recovery alert
        - Clean API for future CNN integration
    """

    # =========================================================
    # CONFIGURATION
    # =========================================================

    # Time between WAV completion and voice
    VOICE_GAP_SECONDS = 0.7

    # How frequently each alert repeats
    REPEAT_INTERVALS = {
        1: 8.0,
        2: 5.0,
        3: 3.0
    }

    # =========================================================
    # INITIALIZATION
    # =========================================================

    def __init__(self):

        self.project_dir = Path(__file__).resolve().parent
        self.sounds_dir = self.project_dir / "sounds"

        # -----------------------------------------------------
        # SOUND FILES
        # -----------------------------------------------------

        self.sound_files = {
            1: self.sounds_dir / "stage1_warning.wav",
            2: self.sounds_dir / "stage2_warning.wav",
            3: self.sounds_dir / "stage3_warning.wav",
            0: self.sounds_dir / "recovery.wav"
        }

        # -----------------------------------------------------
        # VOICE COMMANDS
        # -----------------------------------------------------

        self.voice_messages = {
            1: "Please stay alert.",

            2: "Warning. You are showing signs of drowsiness.",

            3: (
                "Wake up. Severe drowsiness detected. "
                "Please take a break."
            ),

            0: "You are alert. Drive safely."
        }

        # -----------------------------------------------------
        # STATE
        # -----------------------------------------------------

        self.current_stage = 0

        # The last confirmed alert stage.
        # Used to detect recovery correctly.
        self.last_alert_stage = None

        self.running = True

        # -----------------------------------------------------
        # CONDITION VARIABLE
        # -----------------------------------------------------

        self.condition = threading.Condition()

        # -----------------------------------------------------
        # HISTORY
        # -----------------------------------------------------

        self.alert_history = []

        # -----------------------------------------------------
        # BACKGROUND WORKER
        # -----------------------------------------------------

        self.alert_thread = threading.Thread(
            target=self._alert_worker,
            daemon=True
        )

        self.alert_thread.start()

        # -----------------------------------------------------
        # STARTUP
        # -----------------------------------------------------

        print("=" * 65)
        print("VIGILAI INTELLIGENT ALERT SYSTEM")
        print("=" * 65)

        print("\nSound files:")

        for stage, path in self.sound_files.items():

            state_name = self._stage_name(stage)

            if path.exists():

                print(
                    f"  {state_name:<10} ✓ {path.name}"
                )

            else:

                print(
                    f"  {state_name:<10} ✗ MISSING: {path.name}"
                )

        print(
            f"\nVoice gap: "
            f"{self.VOICE_GAP_SECONDS} seconds"
        )

        print("\nAlert system ready.")
        print("=" * 65)

    # =========================================================
    # STAGE NAME
    # =========================================================

    def _stage_name(self, stage):

        names = {
            0: "SAFE",
            1: "WARNING",
            2: "HIGH RISK",
            3: "CRITICAL"
        }

        return names.get(stage, "UNKNOWN")

    # =========================================================
    # PUBLIC API
    # =========================================================

    def update(self, stage):
        """
        Update the current driver state.

        Parameters:
            stage = 0 → Normal
            stage = 1 → Mild drowsiness
            stage = 2 → High risk
            stage = 3 → Critical
        """

        # -----------------------------------------------------
        # VALIDATE INPUT
        # -----------------------------------------------------

        try:

            stage = int(stage)

        except (ValueError, TypeError):

            print(
                "Invalid alert stage:",
                stage
            )

            return

        if stage not in (0, 1, 2, 3):

            print(
                "Invalid stage. "
                "Use 0, 1, 2 or 3."
            )

            return

        # -----------------------------------------------------
        # UPDATE STATE
        # -----------------------------------------------------

        with self.condition:

            old_stage = self.current_stage

            self.current_stage = stage

            # -------------------------------------------------
            # STATE CHANGE
            # -------------------------------------------------

            if stage != old_stage:

                self._log_event(
                    f"Stage changed: "
                    f"{old_stage} -> {stage}"
                )

                print(
                    f"\n[ALERT STATE] "
                    f"{old_stage} -> {stage}"
                )

            # Wake the worker
            self.condition.notify_all()

    # =========================================================
    # ALERT WORKER
    # =========================================================

    def _alert_worker(self):

        while self.running:

            # -------------------------------------------------
            # READ CURRENT STATE
            # -------------------------------------------------

            with self.condition:

                stage = self.current_stage

                # =============================================
                # SAFE / NORMAL
                # =============================================

                if stage == 0:

                    # Recovery only happens when the driver
                    # was previously in an alert state.

                    if self.last_alert_stage is not None:

                        previous_alert = (
                            self.last_alert_stage
                        )

                        print(
                            "\n🔄 DRIVER RECOVERED"
                        )

                        self._play_alert(
                            0
                        )

                        # Recovery handled.
                        self.last_alert_stage = None

                    # Wait for next state change
                    self.condition.wait()

                    continue

                # =============================================
                # DROWSINESS / ALERT STATE
                # =============================================

                current_stage = stage

            # -------------------------------------------------
            # PLAY ALERT
            # -------------------------------------------------

            self._play_alert(
                current_stage
            )

            # Remember which alert is active
            self.last_alert_stage = current_stage

            # -------------------------------------------------
            # GET REPEAT INTERVAL
            # -------------------------------------------------

            interval = self.REPEAT_INTERVALS.get(
                current_stage,
                5.0
            )

            # -------------------------------------------------
            # WAIT FOR:
            #
            # 1. Repeat interval
            # 2. Stage change
            # 3. Shutdown
            # -------------------------------------------------

            with self.condition:

                self.condition.wait_for(
                    lambda:
                    not self.running
                    or self.current_stage != current_stage,
                    timeout=interval
                )

    # =========================================================
    # PLAY ALERT
    # =========================================================

    def _play_alert(self, stage):

        sound_path = self.sound_files.get(
            stage
        )

        message = self.voice_messages.get(
            stage
        )

        print(
            "\n" + "-" * 55
        )

        if stage == 0:

            print(
                "🔄 RECOVERY ALERT"
            )

        else:

            print(
                f"🚨 STAGE {stage} "
                f"{self._stage_name(stage)} ALERT"
            )

        print(
            "-" * 55
        )

        # -----------------------------------------------------
        # PLAY WAV
        # -----------------------------------------------------

        if sound_path and sound_path.exists():

            try:

                print(
                    f"🔊 Playing: "
                    f"{sound_path.name}"
                )

                # IMPORTANT:
                # No SND_ASYNC.
                #
                # Python waits until the WAV completely
                # finishes before continuing.

                winsound.PlaySound(
                    str(sound_path),
                    winsound.SND_FILENAME
                )

                print(
                    "✓ Sound completed"
                )

            except Exception as error:

                print(
                    f"⚠ Sound error: {error}"
                )

        else:

            print(
                f"⚠ Sound file missing:\n"
                f"{sound_path}"
            )

        # -----------------------------------------------------
        # SHORT GAP
        # -----------------------------------------------------

        print(
            f"⏳ Waiting "
            f"{self.VOICE_GAP_SECONDS} seconds..."
        )

        time.sleep(
            self.VOICE_GAP_SECONDS
        )

        # -----------------------------------------------------
        # VOICE
        # -----------------------------------------------------

        if message:

            self._speak(
                message
            )

        print(
            "-" * 55
        )

    # =========================================================
    # TEXT TO SPEECH
    # =========================================================

    def _speak(self, message):

        try:

            print(
                f"🗣️ Voice: {message}"
            )

            # Fresh engine every time.
            # This is more reliable with Windows TTS.

            engine = pyttsx3.init()

            engine.setProperty(
                "rate",
                165
            )

            engine.setProperty(
                "volume",
                1.0
            )

            engine.say(
                message
            )

            engine.runAndWait()

            engine.stop()

            del engine

            print(
                "✓ Voice completed"
            )

        except Exception as error:

            print(
                f"⚠ Voice error: {error}"
            )

    # =========================================================
    # EVENT LOGGING
    # =========================================================

    def _log_event(self, message):

        timestamp = time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        entry = (
            f"[{timestamp}] {message}"
        )

        self.alert_history.append(
            entry
        )

        print(
            "📝",
            entry
        )

    # =========================================================
    # GET HISTORY
    # =========================================================

    def get_history(self):

        return list(
            self.alert_history
        )

    # =========================================================
    # SHUTDOWN
    # =========================================================

    def shutdown(self):

        print(
            "\nShutting down Alert System..."
        )

        self.running = False

        with self.condition:

            self.condition.notify_all()

        if self.alert_thread.is_alive():

            self.alert_thread.join(
                timeout=15
            )

        print(
            "Alert System stopped."
        )


# =============================================================
# STANDALONE TEST
# =============================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 65)
    print("VIGILAI ALERT SYSTEM TEST")
    print("=" * 65)

    alert_system = AlertSystem()

    try:

        # -----------------------------------------------------
        # NORMAL
        # -----------------------------------------------------

        print(
            "\n[TEST 1] NORMAL"
        )

        alert_system.update(0)

        time.sleep(2)

        # -----------------------------------------------------
        # STAGE 1
        # -----------------------------------------------------

        print(
            "\n[TEST 2] STAGE 1"
        )

        alert_system.update(1)

        # Stage 1 repeats every 8 seconds
        time.sleep(10)

        # -----------------------------------------------------
        # STAGE 2
        # -----------------------------------------------------

        print(
            "\n[TEST 3] ESCALATE → STAGE 2"
        )

        alert_system.update(2)

        # Stage 2 repeats every 5 seconds
        time.sleep(7)

        # -----------------------------------------------------
        # STAGE 3
        # -----------------------------------------------------

        print(
            "\n[TEST 4] ESCALATE → STAGE 3"
        )

        alert_system.update(3)

        # Stage 3 repeats every 3 seconds
        time.sleep(8)

        # -----------------------------------------------------
        # RECOVERY
        # -----------------------------------------------------

        print(
            "\n[TEST 5] DRIVER RECOVERED"
        )

        alert_system.update(0)

        print("\nWaiting for recovery alert...")

        # Give Stage 3 voice time to completely finish.
        # then allow recovery sound + voice to play.
        time.sleep(10)

        print(
            "\n"
            + "=" * 65
        )

        print(
            "ALL ALERT TESTS COMPLETED"
        )

        print(
            "=" * 65
        )

    except KeyboardInterrupt:

        print(
            "\nTest interrupted."
        )

    finally:

        alert_system.shutdown()