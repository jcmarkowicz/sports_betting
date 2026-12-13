import streamlit as st
from bundle_reports import render_page

st.title('Vegas vs Model Predictions')
render_page('vegas')
