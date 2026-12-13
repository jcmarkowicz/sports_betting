import streamlit as st
from report_loader import render_page

st.title('Vegas vs Model Predictions')
render_page('vegas')
