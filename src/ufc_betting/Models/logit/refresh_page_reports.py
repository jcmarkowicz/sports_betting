"""Export dashboard backtests and Vegas comparisons from current predictions."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from ufc_betting.config import settings
from Notebooks.Bets.plot_comparison_results import plot_comparison_results
from ufc_betting.Results.vegas_accuracy import load_accuracy_data, plot_accuracy, plot_accuracy_regression


def main():
    predictions = settings.reports_dir / 'model_predictions/logit'
    output = settings.reports_dir / 'backtest_results/logit/inference/open_models'
    params = settings.data_dir / 'kelly_params/inference/open_models'
    coefficients = []
    for split, fit in [('val', 'train'), ('test', 'trainval')]:
        for market in ('open', 'close1', 'close2'):
            print(f'Exporting {split}/{market}', flush=True)
            plot_comparison_results(fit_mode=fit, model_type='open', probability_model='inference',
                                    split=split, odds_type=market, predictions_root=predictions,
                                    params_dir=params, output_dir=output, show_probability_diagnostics=False)
            plt.close('all')
            if split == 'val':
                source = predictions / fit / 'open/inference' / f'{split}_with_{market}.csv'
                data, _ = load_accuracy_data(source, market)
                fig, _ = plot_accuracy(data, split, market)
                settings.plot_pngs_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(settings.plot_pngs_dir / f'val_accuracy_{market}_vegas.png', bbox_inches='tight')
                _, table, fig = plot_accuracy_regression(data, split, market)
                fig.savefig(settings.plot_pngs_dir / f'val_accuracy_regression_{market}_vegas.png', bbox_inches='tight')
                coefficients.append(table.reset_index().assign(market=market))
                plt.close('all')
    destination = settings.reports_dir / 'vegas_accuracy'
    destination.mkdir(exist_ok=True)
    pd.concat(coefficients).to_csv(destination / 'regression_coefficients_open_vegas.csv', index=False)
    (output / 'provenance.json').write_text(json.dumps(dict(predictions=str(predictions),
                                                         policies=str(params)), indent=2))


if __name__ == '__main__':
    main()
