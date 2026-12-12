"""Public entry point for past-date-only statistical features."""


def apply_rolling_stats(ufc_features, config=None):
    """Generate calendar-decayed Bayesian features using completed prior dates."""
    from .calendar_features import build_calendar_features
    from .rate_config import DEFAULT_RATE_CONFIG
    from .feature_functions import opponent_avg_features
    config = config or DEFAULT_RATE_CONFIG
    result = build_calendar_features(ufc_features, config)
    # All builders use the calendar convention: missing attributes are not
    # imputed before entering opponent histories.
    for attr in ('age', 'reach'):
        values = opponent_avg_features(result, attr, config)
        result[f'opp_{attr}_red'], result[f'opp_{attr}_blue'] = values.T
        result[f'opp_{attr}_diff'] = values[:, 0] - values[:, 1]
    return result
