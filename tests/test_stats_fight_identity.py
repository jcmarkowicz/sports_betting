import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ufc_betting.DataPipeline.dataframes.stats import (
    StatsIntegrityError, StatsRepository, canonical_fight_url,
)


CORIA_URL = 'http://ufcstats.com/fight-details/ac39c1f00ae31e58'


def fight(**changes):
    row = dict(event_name='UFC Fight Night: Strickland vs. Hernandez',
               event_date='2026-02-21', fight_url=CORIA_URL,
               fighter_red='Alden Coria', fighter_blue='Luis Gurule',
               winner='Alden Coria')
    return pd.DataFrame([{**row, **changes}])


class StatsFightIdentityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.repo = StatsRepository(root / 'history.csv', root / 'staged.csv')
        fight().to_csv(self.repo.stats_history_file, index=False)

    def test_canonical_url_uses_bout_id(self):
        for alias in (
            CORIA_URL, CORIA_URL.replace('http:', 'https:'),
            'https://www.ufcstats.com/fight-details/AC39C1F00AE31E58/?ref=events',
            '/fight-details/ac39c1f00ae31e58',
        ):
            with self.subTest(alias=alias):
                self.assertEqual(canonical_fight_url(alias), CORIA_URL)
        for unrelated in ('fight/1', 'https://other.com/fight-details/ac39c1f00ae31e58'):
            self.assertEqual(canonical_fight_url(unrelated), unrelated)

    def test_redirected_scrape_does_not_duplicate_historical_fight(self):
        scraped = fight(fight_url=CORIA_URL.replace('http://', 'https://www.'))
        original = scraped.copy(deep=True)
        combined = self.repo.combine_with_history(scraped)
        self.assertEqual(len(combined), 1)
        self.assertEqual(combined.fight_url.iloc[0], CORIA_URL)
        pd.testing.assert_frame_equal(scraped, original)

    def test_new_scrape_replaces_old_metadata_for_same_bout(self):
        combined = self.repo.combine_with_history(fight(
            fight_url=CORIA_URL.replace('http://', 'https://www.'),
            event_name='Corrected event label', winner='NC',
        ))
        self.assertEqual(len(combined), 1)
        self.assertEqual(combined.winner.iloc[0], 'NC')
        self.assertEqual(combined.event_name.iloc[0], 'Corrected event label')

    def test_loading_existing_aliases_deduplicates_both_sources(self):
        rows = pd.concat([fight(), fight(fight_url=CORIA_URL.replace('http:', 'https:'))])
        for path in (self.repo.stats_history_file, self.repo.non_merged_stats_file):
            rows.to_csv(path, index=False)
        self.assertEqual(len(self.repo.load_history()), 1)
        self.assertEqual(len(self.repo.load_non_merged()), 1)
        self.assertEqual(len(self.repo.load_combined()), 1)

    def test_merging_missing_aliases_keeps_latest_result(self):
        fight().to_csv(self.repo.non_merged_stats_file, index=False)
        scraped = pd.concat([
            fight(fight_url=CORIA_URL.replace('http:', 'https:'), winner='NC'),
            fight(fight_url=CORIA_URL.replace('http://', 'https://www.')),
        ])
        merged = self.repo.merge_missing(scraped)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged.winner.iloc[0], 'Alden Coria')
        self.assertEqual(len(self.repo.combine_with_history(merged)), 1)

    def test_distinct_bouts_with_same_fighters_and_date_are_preserved(self):
        combined = self.repo.combine_with_history(fight(
            fight_url='https://www.ufcstats.com/fight-details/1234567890abcdef',
        ))
        self.assertEqual(len(combined), 2)

    def test_identity_fields_are_still_required(self):
        for field in ('fight_url', 'fighter_red', 'fighter_blue', 'event_date', 'event_name'):
            with self.subTest(field=field), self.assertRaisesRegex(StatsIntegrityError, 'null key'):
                self.repo.combine_with_history(fight(**{field: None}))


if __name__ == '__main__':
    unittest.main()
