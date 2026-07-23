"""
Audible-alarm (buzzer/siren) driver.

Hardware note: do NOT wire a loud industrial buzzer/siren directly to a
GPIO pin. GPIO pins on both Raspberry Pi and Jetson boards can safely source
only a few milliamps (roughly 16 mA per pin) at 3.3V -- enough for a small
piezo beeper on a breakout board with its own driver transistor, but not
enough (and often not the right voltage) for a panel-mount industrial
siren. Drive the GPIO into a transistor (or an opto-isolated relay module)
that switches the siren's own 12V/24V supply instead. See
docs/images/buzzer_wiring.svg for the recommended circuit.
"""


class Buzzer:
    """Turns the on-device audible alarm on/off, auto-detecting which GPIO
    library is available for the current board.

    Design choice: rather than requiring the caller to know whether they're
    running on a Jetson or a Raspberry Pi, this class tries both GPIO
    libraries at import time and silently falls back to a "simulate" mode
    (just prints to the console) if neither is present -- e.g. when
    developing/testing this code on a laptop with no GPIO hardware at all.
    main.py never needs to branch on which board it's running on.
    """

    def __init__(self, pin=18):
        """
        Args:
            pin: BCM GPIO pin number (config.BUZZER_PIN). Same numbering
                scheme is used by both RPi.GPIO and Jetson.GPIO when
                `setmode(GPIO.BCM)` is selected, which is why one `pin`
                value works unmodified across both platforms below.
        """
        self.pin = pin
        self.gpio = None
        # `mode` is exposed so main.py can log which driver is actually
        # active on startup (helpful when debugging "why isn't the buzzer
        # firing" on a freshly-flashed board).
        self.mode = "simulate"

        try:
            # Jetson.GPIO ships with NVIDIA's JetPack OS image and exposes
            # (mostly) the same API surface as RPi.GPIO on purpose, to ease
            # porting code between the two ecosystems.
            import Jetson.GPIO as GPIO
            self.gpio = GPIO
            self.mode = "jetson"
        except ImportError:
            try:
                # RPi.GPIO ships preinstalled on Raspberry Pi OS.
                import RPi.GPIO as GPIO
                self.gpio = GPIO
                self.mode = "raspberry_pi"
            except ImportError:
                # Neither library is importable -- we're on a dev machine,
                # a CI runner, or a board without GPIO. Stay in "simulate"
                # mode rather than raising, so the rest of the pipeline
                # (detection, alerting) can still be developed/tested here.
                pass

        if self.gpio is not None:
            self.gpio.setmode(self.gpio.BCM)
            self.gpio.setup(self.pin, self.gpio.OUT)
            self.gpio.output(self.pin, self.gpio.LOW)

    def on(self):
        """Activates the alarm. Called every frame a violation is active
        (main.py), so this must be cheap and idempotent -- calling it while
        already on just re-asserts HIGH, which is harmless."""
        if self.gpio is not None:
            self.gpio.output(self.pin, self.gpio.HIGH)
        else:
            print("[buzzer] ON (simulated - no GPIO library found on this host)")

    def off(self):
        """Deactivates the alarm. Called every frame a violation is NOT
        active, and unconditionally on shutdown (see main.py's `finally`
        block) so the siren never gets stuck on if the process crashes
        mid-violation."""
        if self.gpio is not None:
            self.gpio.output(self.pin, self.gpio.LOW)

    def cleanup(self):
        """Releases the GPIO pin back to its default state. GPIO.cleanup()
        also silences the "channel already in use" warning RPi.GPIO/
        Jetson.GPIO print if this pin is claimed again (e.g. on service
        restart) without a prior cleanup call."""
        if self.gpio is not None:
            self.gpio.cleanup()
