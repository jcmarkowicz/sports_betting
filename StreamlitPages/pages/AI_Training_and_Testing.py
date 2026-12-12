import streamlit as st
from bundle_reports import render_page

st.title('AI Training and Testing')
st.caption('Saved inference-model reports. Validation uses the train-only fit; held-out test uses the train+validation fit. Training reports are in-sample. Closing comparisons use the opening coefficients with the closing odds input.')
st.caption('Probability metrics use settled binary outcomes. ROC AUC measures ranking discrimination; Brier and log loss measure probability error. ECE weights ten calibration-bin gaps by counts. Parlay accuracy uses settled positive-EV top-two tickets, before stake sizing.')
st.caption('Coefficient tables are included only for models with coefficients. *** p < 0.001; ** p < 0.01; * p < 0.05.')
render_page('training')
