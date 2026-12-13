import streamlit as st
from bundle_reports import render_page

st.set_page_config(page_title='Live Results', layout='wide')
st.title('Live Results')
render_page('live')
