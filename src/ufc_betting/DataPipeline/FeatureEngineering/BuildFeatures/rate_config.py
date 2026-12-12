"""Parameters are starting priors, not fitted using validation/test outcomes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RateConfig:
    half_life_years: float = 2.0
    accuracy_prior_attempts: float = 10.0
    share_prior_attempts: float = 20.0
    productivity_prior_minutes: float = 5.0
    adjusted_prior_fights: float = 4.0

    def __post_init__(self):
        import math
        if any(not math.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError('Feature parameters must be finite and positive')

    def prior_minutes(self, feature):
        if feature.startswith('reverse'):
            return 42.0
        if feature.startswith('kd'):
            return 20.0
        if feature.startswith('sub_att'):
            return 12.0
        if feature.startswith('td'):
            return 7.0
        if feature.startswith('control'):
            return 5.0
        return 1.0


DEFAULT_RATE_CONFIG = RateConfig()
