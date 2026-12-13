"""Execute every event-filter notebook and check gated dollar compounding."""
import contextlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ufc_betting.diagnostics import diagnostic_path


def main():
    root = Path(__file__).parent / 'bet_results' / 'event_filter'
    records = []
    for path in sorted(root.rglob('*.ipynb')):
        scope = {}
        notebook = json.loads(path.read_text(encoding='utf-8-sig'))
        with contextlib.redirect_stdout(io.StringIO()):
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    exec(compile(''.join(cell['source']), str(path), 'exec'), scope)
        if path.name == 'trend_smoothing_open.ipynb':
            result = scope['smoothing_results']['EWMA', 5, .02]
            dates = result['events'].index
            returns = result['filtered']['Combined'].reindex(dates, fill_value=0)
            assert returns.loc[~result['events'].opening_keep].eq(0).all()
            wealth = (1 + returns / 100).cumprod().iloc[-1]
            bankroll = scope['bankroll_paths']['Combined', 'Combined'].iloc[-1]
            assert bankroll == 500 * wealth
            records.append(dict(notebook=str(path), final_wealth=float(wealth),
                                final_bankroll=float(bankroll), exact_match=True))
        else:
            for (market, history, method, window, cutoff), result in scope['comparison_results'].items():
                if (method, window, cutoff) != ('EWMA', 5, .02):
                    continue
                returns = result['returns']['Combined']
                assert returns.loc[~result['keep']].eq(0).all()
                final = 500 * (1 + returns / 100).cumprod().iloc[-1]
                summary = scope['bankroll_summary']
                row = summary.loc[(summary.market == market) & (summary.history == history)
                                  & (summary.period == 'Combined') & (summary.strategy == 'Combined')]
                assert len(row) == 1 and row.iloc[0].ending_bankroll == final
            records.append(dict(notebook=str(path), executed=True))
        plt.close('all')
        print(json.dumps(records[-1]), flush=True)
    destination = diagnostic_path('logit', 'event_filter_verification.json')
    destination.write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(f'Diagnostics saved to {destination}', flush=True)


if __name__ == '__main__':
    main()
