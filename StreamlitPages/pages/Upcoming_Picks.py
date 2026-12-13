import streamlit as st
from bundle_reports import render_page

st.title('Upcoming Picks')
bankroll = st.number_input('Total bankroll ($)', min_value=0.0, value=2500.0,
    step=100.0, format='%.2f', key='upcoming_bankroll',
    help='Moneyline and parlay wagers update when you confirm the amount.')
render_page('upcoming', bankroll=bankroll)
