import streamlit as st
from bundle_reports import registry, csv
from ufc_betting.Frontend.registry import ROOT, inside, read_json

st.title('AI Input Features')
st.markdown('Odds: [BestFightOdds](https://www.bestfightodds.com/). Fight statistics: [UFCStats](http://www.ufcstats.com/statistics/events/completed).')
st.write('Lasso ranks features by how long their coefficients persist as the L1 penalty increases. These rankings describe coefficient persistence, rather than causal effects.')
value = registry()
directory = inside(ROOT, value['lasso'])
provenance = read_json(directory / 'provenance.json')
st.caption(f'Latest exported Lasso report: {provenance["source"]}')
for filename, title in [('lasso_paths.png', 'Lasso coefficient paths'), ('lasso_importance.png', 'Lasso feature ranking')]:
    path = directory / filename
    if path.is_file():
        st.subheader(title)
        st.image(str(path), width='stretch')
path = directory / 'ranked_features.csv'
st.subheader('Ranked Input Features')
st.dataframe(csv(str(path), path.stat().st_mtime_ns), hide_index=True, width='stretch')
