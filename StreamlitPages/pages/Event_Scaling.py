import streamlit as st
from bundle_reports import render_page

st.title('Event Scaling')
st.caption('Saved opening-history filter reports for models enabled in the frontend registry. Smoothing comparisons show validation only. Dollar bankroll panels label validation, test and combined periods separately.')
st.caption('All configured filters and the full smoothing sweep are included. Filtered paths skip flat events; volatility and prior-Brier adjustments only reduce stakes. Histories use strictly earlier events.')
render_page('event_scaling')
