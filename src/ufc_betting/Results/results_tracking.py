
import pandas as pd 
from ufc_betting.DataPipeline.utils.github_utils import (
    PublicationBatch, commit_if_changed, delete_and_commit,
)
from ufc_betting.DataPipeline.utils.bets_utils import generate_bets
from ufc_betting.DataPipeline.dataset_workers.update_datasets import get_missing_stats

from ufc_betting.DataPipeline.dataframes.parlays import ParlayDataFrame
from ufc_betting.DataPipeline.dataframes.moneylines import MoneylineDataFrame

from ufc_betting.Results.returns import (
    accuracy_analysis,
    generate_return_plots,
    plot_returns,
    returns_by_date,
)

from ufc_betting.config import settings, config, TEST_START_DATE
from ufc_betting.Frontend.refresh_live import refresh_live

def archive_results(start_date=TEST_START_DATE, delete_old=True):
    """
    Maintain moneyline and parlay history betting results. 

    Give a start date, scrape all stats of odds from now until / including that date. 
    For each event the following is calculated: 
        - Money line results
        - Parlay results
        - Missing odds stats that are not in the original history 
    
    Create and maintain the following 3 dataframes: 
        - df_ml_history: money line results history 
        - df_parlay_history: parlay results history 
        - df_missing_stats: missing stats and odds history 

    How to handle existing ml and parlay files: 
        - delete 
    """

    df_ml_history = MoneylineDataFrame.from_history_file(
        settings.ml_history_file
    )

    df_parlay_history = ParlayDataFrame.from_history_file(
        settings.parlay_history_file
    )

    scraped_stats, scraped_odds, df_feats = get_missing_stats(start_date) 

    commit_if_changed(
        df_feats,
        config.test_feats_file,
        f'Updating Test Features starting at {start_date}',
    )

    for date, event_feats in df_feats.groupby('date'):

        event_feats = event_feats.copy().reset_index(drop=True)
        date_str = date.strftime("%Y-%m-%d")
        d_ts = pd.to_datetime(date_str)  

        # check if event date is in the past 
        if pd.Timestamp.now().normalize() > d_ts:

            df_ml, df_parlay = generate_bets(event_feats, select_odds=None)

            generated_parlay = ParlayDataFrame.from_generated(
                frame=df_parlay,
                event_date=date_str,
            )
            settled_parlay = generated_parlay.with_results(event_feats)
            df_parlay_history = ParlayDataFrame.concatenate(
                df_parlay_history,
                settled_parlay,
            )

            generated_moneyline = MoneylineDataFrame.from_generated(
                frame = df_ml
            )
            settled_moneyline = generated_moneyline.with_results(event_feats)
            df_ml_history = MoneylineDataFrame.concatenate(
                df_ml_history,
                settled_moneyline,
            )

            # all of these deleted files are regenerated in the above functions
            if delete_old: 
                delete_old_files(date_str)

    if df_parlay_history is not None:
        commit_if_changed(
            df_parlay_history.frame,
            settings.parlay_history_file,
            'Updating parlay results',
        )
    if df_ml_history is not None:
        commit_if_changed(
            df_ml_history.frame,
            settings.ml_history_file,
            'updating money line results',
        )


def delete_old_files(date_str):
    """
    Delete ml bets, parlay bets, and event features for a given date.
    """
    ml_fp = settings.ml_bets_dir / f'ml_all_{date_str}.csv'
    delete_and_commit(ml_fp, f'Deleting Money Line bets for event {date_str}')

    parlay_fp = settings.parlay_bets_dir / f'parlay_all_{date_str}.csv'
    delete_and_commit(parlay_fp, f'Deleting parlay bets for event {date_str}')

    features_fp = settings.event_features_dir / f"upcoming_odds_stats_{date_str}.csv"
    delete_and_commit(features_fp, f'Deleting event features for event {date_str}')



def _generate_results():
    archive_results()
    bankroll_results = returns_by_date()

    ml_results = MoneylineDataFrame(
        pd.read_csv(settings.ml_history_file)
    ).frame

    parlay_results = ParlayDataFrame(
        pd.read_csv(settings.parlay_history_file)
    ).frame

    plot_returns(
        ml_results=ml_results,
        parlay_results=parlay_results,
        bankroll_results=bankroll_results,
    )

    accuracy_results, bet_type_results = accuracy_analysis(
        ml_results=ml_results,
        parlay_results=parlay_results,
    )

    commit_if_changed(
        accuracy_results, 
        settings.betting_results_dir / 'prediction_accuracies.csv', 
        f'Updating Bets Accuracies'
    )

    commit_if_changed(
        bet_type_results, 
        settings.betting_results_dir / 'bet_types.csv',
        f'Updating Bet Type Stats'
    )


    generate_return_plots(ml_results, parlay_results, bankroll_results)


def main():
    with PublicationBatch() as publication:
        _generate_results()
        refresh_live(publication=publication, root=settings.project_root / 'frontend_models')
        publication.publish()


if __name__ == "__main__":
    main()
