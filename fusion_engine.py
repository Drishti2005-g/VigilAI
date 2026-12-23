from dataclasses import dataclass
from collections import deque


# ============================================================
# FUSION RESULT
# ============================================================

@dataclass
class FusionResult:

    risk_score: float
    final_stage: int
    reason: str

    candidate_stage: int
    confirmed: bool


# ============================================================
# FUSION ENGINE V2
# ============================================================

class FusionEngine:
    """
    Intelligent fusion layer for VigilAI.

    Combines:

        NTHU CNN probability
                +
        Temporal behavioral stage

    with:

        persistence
        confirmation
        anti-spike protection
        controlled escalation
        recovery confirmation

    IMPORTANT:
    This module does NOT play alerts.
    AlertSystem remains responsible for alerts.
    """

    # --------------------------------------------------------
    # WEIGHTS
    # --------------------------------------------------------

    CNN_WEIGHT = 40.0
    BEHAVIOR_WEIGHT = 60.0

    # --------------------------------------------------------
    # STAGE THRESHOLDS
    # --------------------------------------------------------

    STAGE_1_THRESHOLD = 30.0
    STAGE_2_THRESHOLD = 55.0
    STAGE_3_THRESHOLD = 80.0

    # --------------------------------------------------------
    # PERSISTENCE
    # --------------------------------------------------------

    # Number of consecutive fusion observations required
    # before confirming an elevated stage.

    CONFIRMATION_FRAMES = 4

    # Number of normal observations required before recovery.

    RECOVERY_FRAMES = 5

    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    HISTORY_SIZE = 8

    # --------------------------------------------------------
    # CONSTRUCTOR
    # --------------------------------------------------------

    def __init__(self):

        self.history = deque(
            maxlen=self.HISTORY_SIZE
        )

        self.current_stage = 0

        self.elevated_count = 0

        self.recovery_count = 0

        print("--------------------------------------")
        print("VigilAI Fusion Engine V2")
        print("--------------------------------------")

        print(
            f"CNN weight: {self.CNN_WEIGHT}%"
        )

        print(
            f"Behavior weight: "
            f"{self.BEHAVIOR_WEIGHT}%"
        )

        print(
            f"Confirmation frames: "
            f"{self.CONFIRMATION_FRAMES}"
        )

        print(
            f"Recovery frames: "
            f"{self.RECOVERY_FRAMES}"
        )

        print(
            "Anti-spike protection: ACTIVE"
        )

        print(
            "Fusion engine ready."
        )

        print("--------------------------------------")

    # ========================================================
    # BEHAVIOR → SCORE
    # ========================================================

    @staticmethod
    def behavioral_to_score(stage):

        mapping = {
            0: 0.0,
            1: 40.0,
            2: 70.0,
            3: 100.0
        }

        return mapping.get(
            stage,
            0.0
        )

    # ========================================================
    # RISK → STAGE
    # ========================================================

    def risk_to_stage(self, risk):

        if risk >= self.STAGE_3_THRESHOLD:

            return 3

        if risk >= self.STAGE_2_THRESHOLD:

            return 2

        if risk >= self.STAGE_1_THRESHOLD:

            return 1

        return 0

    # ========================================================
    # CNN / BEHAVIOR FUSION
    # ========================================================

    def calculate_raw_risk(
        self,
        cnn_drowsy_probability,
        behavioral_stage
    ):

        behavioral_stage = max(
            0,
            min(
                3,
                int(behavioral_stage)
            )
        )

        behavior_score = (
            self.behavioral_to_score(
                behavioral_stage
            )
        )

        # ----------------------------------------------------
        # CNN unavailable
        # ----------------------------------------------------

        if cnn_drowsy_probability is None:

            return (
                behavior_score,
                "CNN unavailable; "
                "behavioral evidence only"
            )

        # ----------------------------------------------------
        # CNN probability
        # ----------------------------------------------------

        cnn_probability = max(
            0.0,
            min(
                1.0,
                float(
                    cnn_drowsy_probability
                )
            )
        )

        cnn_score = (
            cnn_probability * 100.0
        )

        # ----------------------------------------------------
        # BASIC WEIGHTED FUSION
        # ----------------------------------------------------

        risk = (

            (
                cnn_score
                *
                self.CNN_WEIGHT
            )

            +

            (
                behavior_score
                *
                self.BEHAVIOR_WEIGHT
            )

        ) / 100.0

        # ----------------------------------------------------
        # DISAGREEMENT PROTECTION
        # ----------------------------------------------------
        #
        # If CNN is highly suspicious but the behavioral
        # system is completely normal, don't allow CNN
        # alone to create a strong alert.
        #

        if (
            behavioral_stage == 0
            and
            cnn_probability >= 0.80
        ):

            risk = min(
                risk,
                29.0
            )

            reason = (
                "CNN high but behavior normal; "
                "possible CNN false positive"
            )

            return risk, reason

        # ----------------------------------------------------
        # CNN MODERATE + BEHAVIOR NORMAL
        # ----------------------------------------------------

        if (
            behavioral_stage == 0
            and
            cnn_probability >= 0.60
        ):

            risk = min(
                risk,
                24.0
            )

            reason = (
                "CNN suspicious but "
                "behavioral evidence absent"
            )

            return risk, reason

        # ----------------------------------------------------
        # STRONG AGREEMENT
        # ----------------------------------------------------

        if (
            behavioral_stage >= 2
            and
            cnn_probability >= 0.70
        ):

            reason = (
                "CNN and behavioral evidence agree"
            )

            return risk, reason

        # ----------------------------------------------------
        # BEHAVIOR DOMINANT
        # ----------------------------------------------------

        if behavioral_stage >= 2:

            reason = (
                "Strong behavioral evidence; "
                "CNN provides supporting evidence"
            )

            return risk, reason

        # ----------------------------------------------------
        # DEFAULT
        # ----------------------------------------------------

        reason = (
            f"CNN={cnn_score:.1f}, "
            f"Behavior={behavior_score:.1f}"
        )

        return risk, reason

    # ========================================================
    # UPDATE
    # ========================================================

    def update(
        self,
        cnn_drowsy_probability,
        behavioral_stage,
        face_detected=True
    ):
        """
        Process one observation.

        Returns FusionResult.
        """

        # ====================================================
        # NO FACE
        # ====================================================

        if not face_detected:

            return FusionResult(

                risk_score=0.0,

                final_stage=self.current_stage,

                reason=(
                    "Face unavailable; "
                    "fusion paused"
                ),

                candidate_stage=self.current_stage,

                confirmed=False
            )

        # ====================================================
        # RAW RISK
        # ====================================================

        raw_risk, reason = (
            self.calculate_raw_risk(
                cnn_drowsy_probability,
                behavioral_stage
            )
        )

        candidate_stage = (
            self.risk_to_stage(
                raw_risk
            )
        )

        # Save observation.

        self.history.append(
            candidate_stage
        )

        # ====================================================
        # ELEVATED RISK
        # ====================================================

        if candidate_stage > 0:

            self.recovery_count = 0

            # ------------------------------------------------
            # Same or higher stage
            # ------------------------------------------------

            if candidate_stage >= self.current_stage:

                self.elevated_count += 1

            else:

                # Candidate is lower than current stage.
                #
                # Don't instantly downgrade.

                self.elevated_count = max(
                    0,
                    self.elevated_count - 1
                )

            # ------------------------------------------------
            # Confirmation
            # ------------------------------------------------

            if (
                self.elevated_count
                >=
                self.CONFIRMATION_FRAMES
            ):

                # Controlled escalation.

                if candidate_stage > self.current_stage:

                    self.current_stage = (
                        candidate_stage
                    )

                    self.elevated_count = 0

        # ====================================================
        # NORMAL
        # ====================================================

        else:

            self.elevated_count = 0

            self.recovery_count += 1

            # ------------------------------------------------
            # Recovery confirmation
            # ------------------------------------------------

            if (
                self.recovery_count
                >=
                self.RECOVERY_FRAMES
            ):

                self.current_stage = 0

                self.recovery_count = 0

        # ====================================================
        # RETURN
        # ====================================================

        return FusionResult(

            risk_score=round(
                raw_risk,
                2
            ),

            final_stage=self.current_stage,

            reason=reason,

            candidate_stage=candidate_stage,

            confirmed=(
                self.current_stage
                ==
                candidate_stage
            )
        )


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    fusion = FusionEngine()

    print("\n")
    print("=" * 70)
    print("VIGILAI FUSION ENGINE V2 TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # TEST 1
    # CNN SPIKE ONLY
    # --------------------------------------------------------

    print("\n")
    print("TEST 1: CNN SPIKE")
    print("-" * 70)

    for i in range(5):

        result = fusion.update(
            cnn_drowsy_probability=0.90,
            behavioral_stage=0
        )

        print(
            f"Frame {i + 1}: "
            f"Risk={result.risk_score}% | "
            f"Candidate={result.candidate_stage} | "
            f"Final={result.final_stage} | "
            f"Confirmed={result.confirmed}"
        )

    # --------------------------------------------------------
    # TEST 2
    # STRONG AGREEMENT
    # --------------------------------------------------------

    print("\n")
    print("TEST 2: CNN + BEHAVIOR AGREEMENT")
    print("-" * 70)

    fusion = FusionEngine()

    for i in range(8):

        result = fusion.update(
            cnn_drowsy_probability=0.85,
            behavioral_stage=2
        )

        print(
            f"Frame {i + 1}: "
            f"Risk={result.risk_score}% | "
            f"Candidate={result.candidate_stage} | "
            f"Final={result.final_stage} | "
            f"Confirmed={result.confirmed}"
        )

    # --------------------------------------------------------
    # TEST 3
    # CRITICAL AGREEMENT
    # --------------------------------------------------------

    print("\n")
    print("TEST 3: CRITICAL AGREEMENT")
    print("-" * 70)

    fusion = FusionEngine()

    for i in range(8):

        result = fusion.update(
            cnn_drowsy_probability=0.95,
            behavioral_stage=3
        )

        print(
            f"Frame {i + 1}: "
            f"Risk={result.risk_score}% | "
            f"Candidate={result.candidate_stage} | "
            f"Final={result.final_stage} | "
            f"Confirmed={result.confirmed}"
        )

    # --------------------------------------------------------
    # TEST 4
    # RECOVERY
    # --------------------------------------------------------

    print("\n")
    print("TEST 4: RECOVERY")
    print("-" * 70)

    fusion = FusionEngine()

    # First establish Stage 2.

    for _ in range(6):

        fusion.update(
            cnn_drowsy_probability=0.85,
            behavioral_stage=2
        )

    print(
        f"Initial stage: "
        f"{fusion.current_stage}"
    )

    # Now normal observations.

    for i in range(8):

        result = fusion.update(
            cnn_drowsy_probability=0.05,
            behavioral_stage=0
        )

        print(
            f"Recovery frame {i + 1}: "
            f"Risk={result.risk_score}% | "
            f"Final={result.final_stage} | "
            f"Confirmed={result.confirmed}"
        )

    # --------------------------------------------------------
    # TEST 5
    # CNN UNAVAILABLE
    # --------------------------------------------------------

    print("\n")
    print("TEST 5: CNN UNAVAILABLE")
    print("-" * 70)

    fusion = FusionEngine()

    for i in range(6):

        result = fusion.update(
            cnn_drowsy_probability=None,
            behavioral_stage=2
        )

        print(
            f"Frame {i + 1}: "
            f"Risk={result.risk_score}% | "
            f"Candidate={result.candidate_stage} | "
            f"Final={result.final_stage}"
        )

    # --------------------------------------------------------
    # FINISHED
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("FUSION ENGINE V2 TEST COMPLETED")
    print("=" * 70)