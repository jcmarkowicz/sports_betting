"""Shared paired bootstrap diagnostics for saved Kelly policies."""
from ufc_betting.BettingStrategy.policies.betting_params import BettingParams
from ufc_betting.BettingStrategy.inputs.frozen_predictions import read_frozen_predictions

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ufc_betting.BettingStrategy.search.decay.exponential_decay import MoneylineDecaySearch
from ufc_betting.BettingStrategy.search.decay.parlay_decay import ParlayDecaySearch


def plot_bootstrap_decay_comparison(report, n_paths=None, seed=42, *, parlay_only=False):
    """Compare saved close1/close2 policies using identical paths within each market.

    Reuse the selected split's saved samples when present; otherwise generate n_paths (1000
    by default). No optimization or parameter writes. n_paths=None loads all
    saved samples. Ruined paths retain their exact crossing loss to the end.
    """
    data_dir = report.data_dir
    initial_bankroll = report.initial_bankroll
    family_label = "Parlay-only" if parlay_only else "Moneylines + parlays"
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    simulations, summary = {}, []
    colors = {"Without lambda": "tab:blue", "With lambda": "tab:orange"}

    for row, market in enumerate(("close1", "close2")):
        params = BettingParams.load(report.params_for_market(market) / f"{market}.json")
        if params.decay_rates is None or params.opening_params is None:
            raise ValueError(f"{market}.json must contain saved decay_rates and opening_params")
        closing = read_frozen_predictions(
            report.prediction_path(market) 
        )
        # Original opening prices from these same fights; predictions stay fixed.
        opening = closing[["date", "fighter_red", "fighter_blue", "dec_open_red", "dec_open_blue"]].copy()
        folder = data_dir / "bootstrapped_events" / ("validation_v1" if report.split == "val" else "test_v1") / market
        mode = "load" if folder.exists() else "generate"
        metadata = json.loads((folder / "metadata.json").read_text()) if mode == "load" else None
        count = n_paths if n_paths is not None else (metadata["n_samples"] if metadata else 1000)
        engine = ParlayDecaySearch(MoneylineDecaySearch(
            closing, opening, params.opening_params, params,
            odds_type=market, k=count, initial_bankroll=initial_bankroll, seed=seed,
            bootstrap_mode=mode, bootstrap_dir=folder if mode == "load" else None,
            sample_with_replacement=metadata["replace"] if metadata else True,
        ))
        # Closing-policy stakes are the use_decay=False baseline; zero lambdas
        # would instead select opening-policy stakes at the closing prices.
        if parlay_only:
            evaluations = {
                "Without lambda": engine.evaluate_parlay_only(policy="closing"),
                "With lambda": engine.evaluate_parlay_only(
                    k_parlay_down=params.decay_rates["k_parlay_down"],
                    k_parlay_up=params.decay_rates["k_parlay_up"],
                ),
            }
        else:
            evaluations = {
                "Without lambda": engine.evaluate(policy="closing"),
                "With lambda": engine.evaluate(**params.decay_rates),
            }
        simulations[market] = {
            "path_indices": engine.path_indices.copy(),
            "bootstrap_mode": mode,
            "bet_family": family_label,
            "evaluations": evaluations,
        }
        for label, evaluated in evaluations.items():
            simulation = evaluated["simulation"]
            paths_pct = (simulation["bankroll"] / initial_bankroll - 1) * 100
            low, median, high = np.percentile(paths_pct, [10, 50, 90], axis=0)
            steps = np.arange(paths_pct.shape[1])
            color = colors[label]
            axes[row, 0].fill_between(steps, low, high, color=color, alpha=.15)
            axes[row, 0].plot(steps, median, color=color, label=label)
            terminal = simulation["terminal_returns"] * 100
            axes[row, 1].step(np.sort(terminal), np.arange(1, len(terminal)+1)/len(terminal),
                              where="post", color=color, label=label)
            summary.append({
                "market": market, "bet_family": family_label, "policy": label, "paths": len(terminal),
                "mean_return_pct": terminal.mean(), "median_return_pct": np.median(terminal),
                "std_return_pct": terminal.std(ddof=1),
                "loss_probability_pct": 100 * np.mean(terminal < 0),
                "ruin_probability_pct": 100 * np.mean(terminal <= -100),
            })
        axes[row, 0].set(title=f"{market}: median path and 10-90% band ({mode}, {count} paths)",
                         xlabel="Scheduled event", ylabel="Cumulative return (%)")
        axes[row, 0].set_yscale("symlog", linthresh=100)
        axes[row, 0].axhline(-100, color="gray", linestyle=":", linewidth=1)
        axes[row, 1].set(title=f"{market}: terminal return distribution (ECDF)",
                         xlabel="Terminal return (%)", ylabel="Fraction of paths at or below return",
                         ylim=(0, 1))
        axes[row, 1].set_xscale("symlog", linthresh=100)
        axes[row, 1].axvline(-100, color="gray", linestyle=":", linewidth=1)
        for ax in axes[row]:
            ax.legend()
            ax.grid(alpha=.2)
    fig.suptitle(f"{family_label}: bootstrap returns with and without saved lambda parameters")
    plt.show()
    summary = pd.DataFrame(summary)
    print(summary.to_string(index=False))
    paired = []
    for market, result in simulations.items():
        baseline = result["evaluations"]["Without lambda"]["simulation"]["terminal_returns"]
        fitted = result["evaluations"]["With lambda"]["simulation"]["terminal_returns"]
        delta_pp = 100 * (fitted - baseline)
        result["paired_terminal_improvement_pp"] = delta_pp
        paired.append({
            "market": market,
            "mean_improvement_pp": delta_pp.mean(),
            "median_improvement_pp": np.median(delta_pp),
            "paths_improved_pct": 100 * np.mean(delta_pp > 1e-10),
            "paths_tied_pct": 100 * np.mean(np.abs(delta_pp) <= 1e-10),
            "p10_improvement_pp": np.percentile(delta_pp, 10),
            "p90_improvement_pp": np.percentile(delta_pp, 90),
        })
    print("Paired terminal-return change: with lambda minus without lambda")
    print(pd.DataFrame(paired).to_string(index=False))
    return simulations, summary
