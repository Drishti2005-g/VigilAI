from alert_system import AlertSystem
import time


alert = AlertSystem()

print("\n===================================")
print("VIGILAI ALERT INTEGRATION TEST")
print("===================================\n")

try:

    # -------------------------------------------------
    # NORMAL
    # -------------------------------------------------

    print("\nSending stage: 0")
    alert.update(0)

    time.sleep(2)

    # -------------------------------------------------
    # STAGE 1
    # -------------------------------------------------

    print("\nSending stage: 1")
    alert.update(1)

    time.sleep(7)

    # -------------------------------------------------
    # STAGE 2
    # -------------------------------------------------

    print("\nSending stage: 2")
    alert.update(2)

    time.sleep(7)

    # -------------------------------------------------
    # STAGE 3
    # -------------------------------------------------

    print("\nSending stage: 3")
    alert.update(3)

    time.sleep(7)

    # -------------------------------------------------
    # RECOVERY
    # -------------------------------------------------

    print("\n===================================")
    print("DRIVER RECOVERED")
    print("Sending stage: 0")
    print("===================================")

    alert.update(0)

    # IMPORTANT:
    # Give recovery sound + voice enough time
    # to completely finish.

    time.sleep(10)

    print("\nRecovery test completed.")

except KeyboardInterrupt:

    print("\nTest interrupted.")

finally:

    alert.shutdown()