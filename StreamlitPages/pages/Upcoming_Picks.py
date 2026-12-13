import streamlit as st
from report_loader import render_page
from ufc_betting.Frontend.wagers import RISK_LEVELS, RISK_LABELS

st.title('Upcoming Picks')
bankroll = st.number_input('Total bankroll ($)', min_value=0.0, value=2500.0,
    step=100.0, format='%.2f', key='upcoming_bankroll',
    help='Moneyline and parlay wagers update when you confirm the amount.')
risk_tolerance = st.selectbox('Risk tolerance', RISK_LEVELS, index=2,
    format_func=RISK_LABELS.get, key='upcoming_risk_tolerance',
    help='Low and Medium use independent Kelly. High uses the selected model/filter policy. '
         'Average assigns one third of the bankroll to each strategy at every event.')
render_page('upcoming', bankroll=bankroll, risk_tolerance=risk_tolerance)
