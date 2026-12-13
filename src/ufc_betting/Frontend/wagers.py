"""Dollar previews from saved wager allocations; no model or policy evaluation."""
import math

import pandas as pd

RISK_LEVELS = ('Low', 'Medium', 'High', 'Average')
RISK_LABELS = {'Low': 'Low — 25% Kelly', 'Medium': 'Medium — 50% Kelly',
               'High': 'High — selected filter', 'Average': 'Average — equal blend of all three'}


def select_risk_wagers(frame, risk_tolerance):
    """Select saved allocations without evaluating models or betting policies."""
    if risk_tolerance not in RISK_LEVELS:
        raise ValueError(f'Unknown risk tolerance: {risk_tolerance}')
    if 'Risk tolerance' not in frame:
        if risk_tolerance != 'High':
            raise ValueError('Saved risk allocations are missing; rebuild Upcoming Picks reports')
        return frame.copy()
    return frame.loc[frame['Risk tolerance'].eq(risk_tolerance)].drop(columns='Risk tolerance').copy()


def rescale_wagers(frame, bankroll, saved_bankroll):
    """Keep saved allocations and filters, changing only their dollar amounts."""
    bankroll, saved_bankroll = float(bankroll), float(saved_bankroll)
    if not math.isfinite(bankroll) or bankroll < 0:
        raise ValueError('Bankroll must be a finite, nonnegative amount')
    if not math.isfinite(saved_bankroll) or saved_bankroll <= 0:
        raise ValueError('Saved wager bankroll must be a finite, positive amount')
    result = frame.copy()
    result['Wager'] = pd.to_numeric(result['Wager'], errors='raise') * (bankroll / saved_bankroll)
    return result
