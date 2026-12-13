"""Render saved frontend assets. No model inference, simulation or search on load."""
from pathlib import Path

import pandas as pd
import streamlit as st

from ufc_betting.Frontend.registry import ROOT, inside, load_registry, read_json, digest, selected_models
from ufc_betting.Frontend.plotly_reports import load_plotly_report
from ufc_betting.Frontend.wagers import rescale_wagers, select_risk_wagers
from ufc_betting.Frontend.report_storage import asset_bytes, read_table

BUILD_COMMAND = 'python frontend_models/build_config.py'


@st.cache_data(show_spinner=False)
def csv(path, version, member=None):
    return read_table(path, member)


@st.cache_data(show_spinner=False)
def plotly_json(path, version, member=None):
    return asset_bytes(path, member).decode('utf-8')


@st.cache_data(show_spinner=False)
def image_bytes(path, version, member=None):
    return asset_bytes(path, member)


def registry():
    try:
        return load_registry()
    except (OSError, ValueError, KeyError) as error:
        st.info(f'Frontend models are not ready: {error}. Run `{BUILD_COMMAND}`.')
        st.stop()


def catalog(model, section):
    bundle = inside(ROOT, model['directory'])
    try:
        index = read_json(bundle / 'reports/index.json')
        saved = index['sections'][section]
        if saved.get('configuration') != model or saved.get('filters_sha256') != digest(bundle / 'filters.json'):
            raise ValueError('Model selections or filters changed after the last report build')
        if section not in ('live', 'upcoming', 'vegas'):
            st.caption(f'{model["label"]} | Saved report: {saved["built_at"]}')
        return bundle, saved['items']
    except (OSError, KeyError, ValueError) as error:
        st.info(f'Saved {section} reports are unavailable: {error}. Run `{BUILD_COMMAND}`.')
        return bundle, []


def render_asset(bundle, item, *, key='', section=None):
    path = inside(bundle, item['path'])
    if not path.is_file():
        st.info(f'Missing saved report: {path.name}. Run `{BUILD_COMMAND}`.')
        return
    if item.get('hidden'):
        return
    st.subheader(item['title'])
    if item.get('caption'):
        st.caption(item['caption'])
    if item['kind'] == 'image':
        st.image(image_bytes(str(path), path.stat().st_mtime_ns, item.get('member')), width='stretch')
    elif item['kind'] == 'plotly':
        figure = load_plotly_report(plotly_json(str(path), path.stat().st_mtime_ns, item.get('member')))
        if section != 'live':
            figure.update_layout(template='none', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color=None))
        st.plotly_chart(figure, width='stretch', theme=None if section == 'live' else 'streamlit', key=f'{key}_{item["path"]}_{item.get("member", "")}',
                        config={'displaylogo':False, 'scrollZoom':False})
    else:
        frame = csv(str(path), path.stat().st_mtime_ns, item.get('member'))
        formats = {'Wager':st.column_config.NumberColumn(format='$%.2f'),
                   'Win probability':st.column_config.NumberColumn(format='%.3f')}
        if section == 'live' and item['title'] == 'Total bankroll statistics':
            formats.update({name: st.column_config.NumberColumn(format='$%.2f' if '($)' in name else '%.2f')
                            for name in frame.select_dtypes(include='number') if name != 'Active settled events'})
        st.dataframe(frame, hide_index=True, width='stretch',
                     column_config=formats)


def render_page(section, *, bankroll=None, risk_tolerance='High'):
    value = registry()
    selected = selected_models(value, section)
    live_others = False
    if section == 'live':
        live_others = st.checkbox('Show other configured model/filter pairs',
            value=value.get('show_other_live_pairs', False) or any(
                spec.get('show_other_live_filters', False) for _, _, spec in selected), key='other_live_pairs')
        if not live_others:
            selected = [(model, market, spec) for model, market, spec in selected if spec.get('live_default', False)]
    if not selected:
        st.info(f'No models have display.{section} enabled in frontend_models/registry.json.')
        return
    for model in value['models']:
        markets = [market for candidate, market, spec in selected if candidate['id'] == model['id']]
        if not markets:
            continue
        bundle, items = catalog(model, section)
        if section == 'training':
            groups = list(dict.fromkeys(item.get('group', 'Reports') for item in items))
            if groups:
                for tab, group in zip(st.tabs(groups), groups):
                    with tab:
                        for item in items:
                            if item.get('group', 'Reports') == group and item.get('market') in (None, *markets):
                                render_asset(bundle, item, key=model['id'])
            continue
        if section == 'upcoming':
            from datetime import datetime
            from zoneinfo import ZoneInfo
            groups = {group for item in items for group in item.get('groups', [item.get('group')]) if group}
            for group in sorted(groups):
                if group < datetime.now(ZoneInfo('America/New_York')).date().isoformat():
                    continue
                st.header(group)
                for item in items:
                    if group in item.get('groups', [item.get('group')]) and not item.get('hidden'):
                        path = inside(bundle, item['path'])
                        frame = csv(str(path), path.stat().st_mtime_ns, item.get('member'))
                        if item.get('group_column'):
                            column = item['group_column']
                            frame = frame.loc[frame[column].eq(group)].drop(columns=[column])
                        frame = frame.loc[frame.Market.isin(markets)]
                        try:
                            frame = select_risk_wagers(frame, risk_tolerance)
                        except ValueError as error:
                            st.info(f'{error}. Run `{BUILD_COMMAND}`.')
                            continue
                        if bankroll is not None:
                            frame = rescale_wagers(frame, bankroll, model['upcoming_bankroll'])
                        st.subheader(item['title'])
                        st.dataframe(frame, hide_index=True, width='stretch',
                            column_config={'Wager':st.column_config.NumberColumn(format='$%.2f'),
                                'Win probability':st.column_config.NumberColumn(format='%.3f')})
            if not groups:
                st.info('No upcoming event reports have been built from local event features.')
            continue
        for tab, market in zip(st.tabs(markets), markets):
            with tab:
                spec = model['markets'][market]
                show_other = False
                if section == 'live':
                    show_other = live_others
                    filters = read_json(bundle / 'filters.json')[market]
                    chosen = next(c for c in filters if c['id'] == spec['best_filter'])
                    st.caption(f'Default pair: {model["id"]} | {chosen["label"]}')
                for item in items:
                    if item.get('market') not in (None, market):
                        continue
                    if section == 'live' and item.get('pair') and not show_other and item['pair'] != spec['best_filter']:
                        continue
                    if section == 'live' and item['title'] == 'Configured live filter results' and not show_other:
                        path = inside(bundle, item['path'])
                        summary = csv(str(path), path.stat().st_mtime_ns, item.get('member'))
                        st.dataframe(summary.loc[summary.filter_id.eq(spec['best_filter'])], hide_index=True, width='stretch')
                        continue
                    if item.get('filter_label'):
                        st.caption(item['filter_label'])
                    render_asset(bundle, item, key=f'{model["id"]}_{market}', section=section)
