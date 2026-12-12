import streamlit as st
from bundle_reports import render_page

st.title('Vegas vs Model Predictions')
st.caption('Saved validation reports for models with display.vegas enabled. Model and Vegas metrics use the same eligible fights. Closing markets use the opening-trained model with closing inputs.')
render_page('vegas')
