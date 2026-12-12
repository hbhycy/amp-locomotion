"""Forward command correction at 50 Hz, shared by tests and native evaluation."""
from dataclasses import dataclass, field


@dataclass
class SpeedCommand:
    gain: float = 0.68
    feedback: bool = True
    release: str | None = "immediate"
    integral_gain: float = 1.0
    filtered: float = field(default=0., init=False)
    correction: float = field(default=0., init=False)

    def apply(self, target):
        if self.release not in (None, "immediate", "near_rest"):
            raise ValueError("Unknown release mode")
        release = target == 0 and (self.release == "immediate" or
                                  (self.release == "near_rest" and abs(self.filtered) < 0.10))
        if release or not self.feedback:
            self.correction = 0.
        else:
            delta = 0.02 * self.integral_gain * (target - self.filtered)
            self.correction = min(0.4, max(-0.4, self.correction + delta))
        return self.gain * target + self.correction

    def observe(self, forward_velocity):
        self.filtered += 0.04 * (forward_velocity - self.filtered)
