"""Dollar previews from saved wager allocations; no model or policy evaluation."""
import math

import pandas as pd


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
