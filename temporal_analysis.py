from collections import deque
from dataclasses import dataclass
from statistics import median


# ============================================================
# TEMPORAL RESULT
# ============================================================

@dataclass
class TemporalResult:

    ear: float
    mar: float

    head_pitch: float | None
    head_yaw: float | None
    head_roll: float | None

    eyes_closed: bool
    prolonged_eye_closure: bool

    yawn_detected: bool
    excessive_blinks: bool

    head_tilt_detected: bool

    drowsiness_score: int
    alert_stage: int
    alert_text: str


# ============================================================
# TEMPORAL ANALYZER
# ============================================================

class TemporalAnalyzer:
    """
    Temporal multi-cue analysis layer for VigilAI.

    The system deliberately avoids making a drowsiness
    decision from a single frame.

    Signals:

        EAR
            Eye closure

        MAR
            Yawning

        Blink frequency
            Excessive blinking over a time window

        Pitch
            Head movement up/down

        Yaw
            Head turning left/right

        Roll
            Sideways head tilt

    IMPORTANT:

        Yaw is NOT directly treated as drowsiness.

        Turning the head left/right may be useful later
        for distraction detection, but should not by itself
        make the driver "drowsy".

        Roll and sustained downward pitch are used as
        head-posture cues for drowsiness.

        A significant yaw turn blocks those cues so that
        left/right head turns do not become false drowsiness
        detections.
    """

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(
        self,

        window_seconds=5.0,

        # ----------------------------------------------------
        # Facial thresholds
        # ----------------------------------------------------

        ear_threshold=0.25,
        mar_threshold=0.55,

        # ----------------------------------------------------
        # Sustained behaviour
        # ----------------------------------------------------

        prolonged_eye_seconds=1.5,
        yawn_min_seconds=1.0,

        # ----------------------------------------------------
        # Blink behaviour
        # ----------------------------------------------------

        excessive_blinks_per_window=10,

        # ----------------------------------------------------
        # Head-pose thresholds
        # ----------------------------------------------------

        pitch_threshold=15.0,
        yaw_threshold=20.0,
        roll_threshold=15.0,

        # ----------------------------------------------------
        # Head movement persistence
        # ----------------------------------------------------

        head_tilt_min_seconds=1.0,

        # ----------------------------------------------------
        # Head-pose separation
        # ----------------------------------------------------

        head_pose_yaw_gate=25.0,
        head_pose_recovery_seconds=0.5,

        # ----------------------------------------------------
        # Stage stabilization
        # ----------------------------------------------------

        stage_hold_seconds=0.75,
        recovery_hold_seconds=0.75,

        # ----------------------------------------------------
        # Baseline calibration
        # ----------------------------------------------------

        baseline_seconds=3.0,
    ):

        # ====================================================
        # CONFIGURATION
        # ====================================================

        self.window_seconds = window_seconds

        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold

        self.prolonged_eye_seconds = (
            prolonged_eye_seconds
        )

        self.yawn_min_seconds = (
            yawn_min_seconds
        )

        self.excessive_blinks_per_window = (
            excessive_blinks_per_window
        )

        self.pitch_threshold = pitch_threshold
        self.yaw_threshold = yaw_threshold
        self.roll_threshold = roll_threshold

        self.head_tilt_min_seconds = (
            head_tilt_min_seconds
        )

        self.head_pose_yaw_gate = (
            max(
                float(head_pose_yaw_gate),
                float(yaw_threshold)
            )
        )

        self.head_pose_recovery_seconds = (
            max(
                0.0,
                float(head_pose_recovery_seconds)
            )
        )

        self.stage_hold_seconds = (
            stage_hold_seconds
        )

        self.recovery_hold_seconds = (
            recovery_hold_seconds
        )

        self.baseline_seconds = (
            baseline_seconds
        )

        # ====================================================
        # TEMPORAL HISTORIES
        # ====================================================

        self.ear_history = deque()
        self.mar_history = deque()

        self.pitch_history = deque()
        self.yaw_history = deque()
        self.roll_history = deque()

        self.blink_times = deque()

        # ====================================================
        # EVENT TIMERS
        # ====================================================

        self.eye_closed_start = None

        self.yawn_start = None

        self.head_tilt_start = None

        # ----------------------------------------------------
        # Yaw transition guard.
        # ----------------------------------------------------

        self.yaw_stable_start = None

        # ====================================================
        # BASELINE CALIBRATION
        # ====================================================

        self.pitch_baseline_samples = deque()
        self.yaw_baseline_samples = deque()
        self.roll_baseline_samples = deque()

        self.pitch_baseline = None
        self.yaw_baseline = None
        self.roll_baseline = None

        self.baseline_complete = False

        # ====================================================
        # STAGE STATE
        # ====================================================

        self.stable_stage = 0

        self.candidate_stage = 0
        self.candidate_stage_start = None

        self.recovery_start = None

    # ========================================================
    # HISTORY HELPERS
    # ========================================================

    def _trim(
        self,
        history,
        now,
        window=None
    ):

        if window is None:
            window = self.window_seconds

        cutoff = now - window

        while (
            history
            and
            history[0][0] < cutoff
        ):

            history.popleft()

    # ========================================================

    def _add(
        self,
        history,
        now,
        value,
        window=None
    ):

        if value is None:
            return

        history.append(
            (
                now,
                float(value)
            )
        )

        self._trim(
            history,
            now,
            window
        )

    # ========================================================
    # ROBUST AVERAGE
    # ========================================================

    @staticmethod
    def _median(
        history,
        fallback
    ):

        if not history:

            if fallback is None:
                return None

            return float(fallback)

        return float(
            median(
                value
                for _, value in history
            )
        )

    # ========================================================
    # ANGLE NORMALIZATION
    # ========================================================

    @staticmethod
    def _normalize_angle(angle):

        if angle is None:
            return None

        angle = float(angle)

        while angle > 90.0:
            angle -= 180.0

        while angle < -90.0:
            angle += 180.0

        return angle

    # ========================================================

    @classmethod
    def _angle_delta(cls, current, baseline):
        """
        Return the shortest signed delta for a 180-degree
        periodic head-pose angle.
        """

        if current is None or baseline is None:
            return None

        return cls._normalize_angle(
            float(current) - float(baseline)
        )

    # ========================================================
    # CALIBRATION
    # ========================================================

    def _update_baseline(
        self,
        now,
        pitch,
        yaw,
        roll
    ):
        """
        Establish a neutral head-pose baseline.

        Median is used instead of mean so that one or two
        noisy pose estimates do not move the baseline badly.
        """

        if self.baseline_complete:
            return

        if pitch is not None:

            self.pitch_baseline_samples.append(
                (now, pitch)
            )

            self._trim(
                self.pitch_baseline_samples,
                now,
                self.baseline_seconds
            )

        if yaw is not None:

            self.yaw_baseline_samples.append(
                (now, yaw)
            )

            self._trim(
                self.yaw_baseline_samples,
                now,
                self.baseline_seconds
            )

        if roll is not None:

            self.roll_baseline_samples.append(
                (now, roll)
            )

            self._trim(
                self.roll_baseline_samples,
                now,
                self.baseline_seconds
            )

        # ----------------------------------------------------
        # We need all three axes.
        # ----------------------------------------------------

        if not (
            self.pitch_baseline_samples
            and
            self.yaw_baseline_samples
            and
            self.roll_baseline_samples
        ):

            return

        # ----------------------------------------------------
        # Make sure we have actually accumulated enough time.
        # ----------------------------------------------------

        start_time = max(
            self.pitch_baseline_samples[0][0],
            self.yaw_baseline_samples[0][0],
            self.roll_baseline_samples[0][0]
        )

        if (
            now - start_time
            <
            self.baseline_seconds * 0.75
        ):

            return

        # ----------------------------------------------------
        # Calculate robust baseline.
        # ----------------------------------------------------

        self.pitch_baseline = float(
            median(
                value
                for _, value
                in self.pitch_baseline_samples
            )
        )

        self.yaw_baseline = float(
            median(
                value
                for _, value
                in self.yaw_baseline_samples
            )
        )

        self.roll_baseline = float(
            median(
                value
                for _, value
                in self.roll_baseline_samples
            )
        )

        self.baseline_complete = True

    # ========================================================
    # STAGE STABILIZATION
    # ========================================================

    def _stabilize_stage(
        self,
        raw_stage,
        now
    ):

        # ----------------------------------------------------
        # Nothing changed.
        # ----------------------------------------------------

        if raw_stage == self.stable_stage:

            self.candidate_stage = (
                raw_stage
            )

            self.candidate_stage_start = None
            self.recovery_start = None

            return self.stable_stage

        # ----------------------------------------------------
        # Stage is decreasing.
        # ----------------------------------------------------

        if raw_stage < self.stable_stage:

            if self.recovery_start is None:

                self.recovery_start = now

                return self.stable_stage

            recovery_duration = (
                now
                -
                self.recovery_start
            )

            if (
                recovery_duration
                >=
                self.recovery_hold_seconds
            ):

                self.stable_stage = (
                    raw_stage
                )

                self.candidate_stage = (
                    raw_stage
                )

                self.candidate_stage_start = None

                self.recovery_start = None

            return self.stable_stage

        # ----------------------------------------------------
        # Stage is increasing.
        # ----------------------------------------------------

        self.recovery_start = None

        if (
            raw_stage
            !=
            self.candidate_stage
        ):

            self.candidate_stage = (
                raw_stage
            )

            self.candidate_stage_start = (
                now
            )

            return self.stable_stage

        if self.candidate_stage_start is not None:

            duration = (
                now
                -
                self.candidate_stage_start
            )

            if (
                duration
                >=
                self.stage_hold_seconds
            ):

                self.stable_stage = (
                    self.candidate_stage
                )

                self.candidate_stage_start = None

        return self.stable_stage

    # ========================================================
    # MAIN UPDATE
    # ========================================================

    def update(
        self,
        now,
        ear,
        mar,
        blink_detected=False,
        head_pitch=None,
        head_yaw=None,
        head_roll=None
    ):

        # ====================================================
        # 1. NORMALIZE HEAD POSE
        # ====================================================

        normalized_pitch = (
            self._normalize_angle(
                head_pitch
            )
        )

        normalized_yaw = (
            self._normalize_angle(
                head_yaw
            )
        )

        normalized_roll = (
            self._normalize_angle(
                head_roll
            )
        )

        # ====================================================
        # 2. STORE FRAME DATA
        # ====================================================

        self._add(
            self.ear_history,
            now,
            ear
        )

        self._add(
            self.mar_history,
            now,
            mar
        )

        self._add(
            self.pitch_history,
            now,
            normalized_pitch
        )

        self._add(
            self.yaw_history,
            now,
            normalized_yaw
        )

        self._add(
            self.roll_history,
            now,
            normalized_roll
        )

        # ====================================================
        # 3. SHORT TEMPORAL SMOOTHING
        # ====================================================

        short_window = 1.0

        self._trim(
            self.ear_history,
            now,
            short_window
        )

        self._trim(
            self.mar_history,
            now,
            short_window
        )

        self._trim(
            self.pitch_history,
            now,
            short_window
        )

        self._trim(
            self.yaw_history,
            now,
            short_window
        )

        self._trim(
            self.roll_history,
            now,
            short_window
        )

        # ----------------------------------------------------
        # Median reduces sudden landmark spikes.
        # ----------------------------------------------------

        smooth_ear = self._median(
            self.ear_history,
            ear
        )

        smooth_mar = self._median(
            self.mar_history,
            mar
        )

        smooth_pitch = self._median(
            self.pitch_history,
            normalized_pitch
        )

        smooth_yaw = self._median(
            self.yaw_history,
            normalized_yaw
        )

        smooth_roll = self._median(
            self.roll_history,
            normalized_roll
        )

        # ====================================================
        # 4. CALIBRATION
        # ====================================================

        self._update_baseline(
            now,
            smooth_pitch,
            smooth_yaw,
            smooth_roll
        )

        # ====================================================
        # 5. BLINK WINDOW
        # ====================================================

        if blink_detected:

            self.blink_times.append(now)

        blink_cutoff = (
            now
            -
            self.window_seconds
        )

        while (
            self.blink_times
            and
            self.blink_times[0]
            <
            blink_cutoff
        ):

            self.blink_times.popleft()

        excessive_blinks = (
            len(self.blink_times)
            >=
            self.excessive_blinks_per_window
        )

        # ====================================================
        # 6. EYE CLOSURE
        # ====================================================

        eyes_closed = (
            smooth_ear
            <
            self.ear_threshold
        )

        if eyes_closed:

            if self.eye_closed_start is None:

                self.eye_closed_start = now

            eye_closed_duration = (
                now
                -
                self.eye_closed_start
            )

        else:

            eye_closed_duration = 0.0

            self.eye_closed_start = None

        prolonged_eye_closure = (
            eye_closed_duration
            >=
            self.prolonged_eye_seconds
        )

        # ====================================================
        # 7. YAWN
        # ====================================================

        mouth_open = (
            smooth_mar
            >
            self.mar_threshold
        )

        yawn_detected = False

        if mouth_open:

            if self.yawn_start is None:

                self.yawn_start = now

            yawn_duration = (
                now
                -
                self.yawn_start
            )

            # Keep yawn active for as long as the mouth
            # remains open after the minimum duration.

            if (
                yawn_duration
                >=
                self.yawn_min_seconds
            ):

                yawn_detected = True

        else:

            self.yawn_start = None

        # ====================================================
        # 8. HEAD-POSE DEVIATION
        # ====================================================

        pitch_delta = self._angle_delta(
            smooth_pitch,
            self.pitch_baseline
        )

        yaw_delta = self._angle_delta(
            smooth_yaw,
            self.yaw_baseline
        )

        roll_delta = self._angle_delta(
            smooth_roll,
            self.roll_baseline
        )

        # ====================================================
        # 9. HEAD-POSE CUES
        # ====================================================

        yaw_abnormal = (
            yaw_delta is not None
            and
            abs(yaw_delta)
            >=
            self.yaw_threshold
        )

        yaw_pose_gate_active = (
            yaw_delta is not None
            and
            abs(yaw_delta)
            >=
            self.head_pose_yaw_gate
        )

        roll_abnormal = (
            roll_delta is not None
            and
            abs(roll_delta)
            >=
            self.roll_threshold
        )

        # ----------------------------------------------------
        # Positive pitch deviation is treated as downward
        # movement for the current camera/pose convention.
        # ----------------------------------------------------

        pitch_down = (
            pitch_delta is not None
            and
            pitch_delta
            >=
            self.pitch_threshold
        )

        # ----------------------------------------------------
        # Keep track of whether yaw has been stable.
        # ----------------------------------------------------

        if yaw_pose_gate_active:

            self.yaw_stable_start = None

        else:

            if self.yaw_stable_start is None:

                self.yaw_stable_start = now

        yaw_stable_long_enough = (
            self.yaw_stable_start is not None
            and
            (
                now
                -
                self.yaw_stable_start
            )
            >=
            self.head_pose_recovery_seconds
        )

        # ----------------------------------------------------
        # Valid head posture for drowsiness.
        # ----------------------------------------------------

        head_pose_abnormal = (
            roll_abnormal
            or
            pitch_down
        )

        head_pose_allowed = (
            self.baseline_complete
            and
            not yaw_pose_gate_active
            and
            yaw_stable_long_enough
        )

        valid_head_pose = (
            head_pose_allowed
            and
            head_pose_abnormal
        )

        # ====================================================
        # 10. SUSTAINED HEAD-POSE CUE
        # ====================================================

        head_tilt_detected = False

        if valid_head_pose:

            if self.head_tilt_start is None:

                self.head_tilt_start = now

            head_tilt_duration = (
                now
                -
                self.head_tilt_start
            )

            if (
                head_tilt_duration
                >=
                self.head_tilt_min_seconds
            ):

                head_tilt_detected = True

        else:

            self.head_tilt_start = None

        # ====================================================
        # 11. MULTI-CUE SCORE
        # ====================================================

        score = 0

        active_cues = 0

        # ----------------------------------------------------
        # Prolonged eye closure
        # ----------------------------------------------------

        if prolonged_eye_closure:

            score += 4

            active_cues += 1

        # ----------------------------------------------------
        # Short eye closure
        # ----------------------------------------------------

        elif eyes_closed:

            score += 1

        # ----------------------------------------------------
        # Yawn
        # ----------------------------------------------------

        if yawn_detected:

            score += 2

            active_cues += 1

        # ----------------------------------------------------
        # Excessive blinking
        # ----------------------------------------------------

        if excessive_blinks:

            score += 1

            active_cues += 1

        # ----------------------------------------------------
        # Sustained head posture
        # ----------------------------------------------------

        if head_tilt_detected:

            score += 2

            active_cues += 1

        # ====================================================
        # 12. RAW RISK STAGE
        # ====================================================

        # ----------------------------------------------------
        # CRITICAL
        # ----------------------------------------------------

        if (
            prolonged_eye_closure
            and
            (
                yawn_detected
                or
                head_tilt_detected
                or
                excessive_blinks
            )
        ):

            raw_stage = 3

        elif active_cues >= 3:

            raw_stage = 3

        # ----------------------------------------------------
        # HIGH RISK
        # ----------------------------------------------------

        elif prolonged_eye_closure:

            raw_stage = 2

        elif (
            yawn_detected
            and
            head_tilt_detected
        ):

            raw_stage = 2

        elif active_cues >= 2:

            raw_stage = 2

        # ----------------------------------------------------
        # WARNING
        # ----------------------------------------------------

        elif (
            yawn_detected
            or
            excessive_blinks
            or
            head_tilt_detected
            or
            eyes_closed
        ):

            raw_stage = 1

        # ----------------------------------------------------
        # NORMAL
        # ----------------------------------------------------

        else:

            raw_stage = 0

        # ====================================================
        # 13. STAGE STABILIZATION
        # ====================================================

        stage = self._stabilize_stage(
            raw_stage,
            now
        )

        # ====================================================
        # 14. KEEP SCORE AND STAGE CONSISTENT
        # ====================================================

        if stage == 0:

            stable_score = 0

        elif stage == 1:

            stable_score = max(
                2,
                score
            )

        elif stage == 2:

            stable_score = max(
                4,
                score
            )

        else:

            stable_score = max(
                7,
                score
            )

        # ====================================================
        # 15. ALERT TEXT
        # ====================================================

        if stage == 3:

            alert_text = (
                "CRITICAL DROWSINESS"
            )

        elif stage == 2:

            alert_text = (
                "HIGH DROWSINESS RISK"
            )

        elif stage == 1:

            alert_text = (
                "DROWSINESS WARNING"
            )

        else:

            alert_text = "NORMAL"

        # ====================================================
        # 16. RETURN
        # ====================================================

        return TemporalResult(

            ear=smooth_ear,

            mar=smooth_mar,

            head_pitch=smooth_pitch,

            head_yaw=smooth_yaw,

            head_roll=smooth_roll,

            eyes_closed=(
                eyes_closed
            ),

            prolonged_eye_closure=(
                prolonged_eye_closure
            ),

            yawn_detected=(
                yawn_detected
            ),

            excessive_blinks=(
                excessive_blinks
            ),

            head_tilt_detected=(
                head_tilt_detected
            ),

            drowsiness_score=(
                stable_score
            ),

            alert_stage=(
                stage
            ),

            alert_text=(
                alert_text
            )
        )