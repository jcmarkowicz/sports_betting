import streamlit as st
from bundle_reports import render_page

st.title('Upcoming Picks')
render_page('upcoming')
