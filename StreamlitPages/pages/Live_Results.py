import streamlit as st
from bundle_reports import render_page

st.set_page_config(page_title='Live Results', layout='wide')
st.title('Live Results')
st.caption('Tracked fights recalculated with each bundled train+validation model and saved Kelly policy. The configured best filter is shown by default. These are reconstructed strategy results, rather than a record of wagers placed. Coverage tables identify fights missing required model inputs.')
render_page('live')
