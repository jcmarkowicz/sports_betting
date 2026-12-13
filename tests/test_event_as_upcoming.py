"""An ongoing card admits only explicit unfinished matchup rows."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from ufc_betting.DataPipeline.dataset_workers.event_as_upcoming import event_snapshot, replace_card


def row(a, b, *, flag='', method='', round_='', time='', matchup=True, title=False):
    cells = [flag, f'<a href="/fighter-details/{a}">{a}</a><a href="/fighter-details/{b}">{b}</a>',
             '', '', f'<a href="/fight-details/{a}{b}">View<br>Matchup</a>' if matchup else '1 0',
             '', 'Lightweight' + ('<img src="/belt.png">' if title else ''), method, round_, time]
    return '<tr class="b-fight-details__table-row">' + ''.join(
        f'<td class="b-fight-details__table-col">{c}</td>' for c in cells) + '</tr>'


def page(rows):
    return '<span class="b-content__title-highlight">Test Card</span>' \
        '<li class="b-list__box-list-item">DATE: December 12, 2026</li>' \
        '<li class="b-list__box-list-item">LOCATION: Las Vegas</li>' \
        '<tbody class="b-fight-details__table-body">' + ''.join(rows) + '</tbody>'


class OngoingEventTests(unittest.TestCase):
    url='https://www.ufcstats.com/event-details/test'

    def test_completed_draw_nc_and_live_result_rows_are_excluded(self):
        html=page([row('A','B',title=True),row('C','D',flag='Win',matchup=False,method='DEC',round_='3',time='5:00'),
                   row('E','F',flag='Draw'),row('G','H',flag='NC'),row('I','J',round_='1'),row('K','L')])
        snapshot=event_snapshot(html,self.url)
        self.assertEqual([f['fighter_red'] for f in snapshot['pending']],['A','K'])
        self.assertEqual([f['bout_position'] for f in snapshot['pending']],[1,6])
        self.assertEqual(len(snapshot['excluded']),4)
        self.assertEqual(snapshot['pending'][0]['title_fight'],1)
        self.assertEqual(snapshot['pending'][1]['title_fight'],0)
        self.assertEqual(snapshot['event_date'],'2026-12-12')
        self.assertEqual(snapshot['pending'][0]['fight_url'],'https://www.ufcstats.com/fight-details/AB')

    def test_newly_completed_fight_disappears_on_recheck(self):
        before=event_snapshot(page([row('A','B'),row('C','D')]),self.url)
        after=event_snapshot(page([row('A','B'),row('C','D',flag='Win')]),self.url)
        remaining={f['fight_url'] for f in after['pending']}
        kept=[f for f in before['pending'] if f['fight_url'] in remaining]
        self.assertEqual([f['fighter_red'] for f in kept],['A'])

    def test_unrecognized_page_fails_instead_of_treating_everything_as_pending(self):
        with self.assertRaisesRegex(ValueError,'missing'):
            event_snapshot('<html>Loading...</html>',self.url)

    def test_card_replacement_preserves_other_event_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'upcoming.csv'
            pd.DataFrame(dict(event_date=['2026-12-12','2027-01-16'],fighter_red=['Completed','Future'])).to_csv(path,index=False)
            replace_card(path,pd.DataFrame(dict(event_date=['2026-12-12'],fighter_red=['Unfinished'])),'2026-12-12')
            saved=pd.read_csv(path)
        self.assertEqual(saved.fighter_red.tolist(),['Future','Unfinished'])


if __name__ == '__main__':
    unittest.main()
