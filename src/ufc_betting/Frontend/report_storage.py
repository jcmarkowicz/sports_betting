"""One deterministic, replaceable archive per frontend report section."""
from io import BytesIO
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from .registry import inside


SECTIONS = {'training', 'backtest', 'strategy', 'event_scaling', 'vegas', 'live', 'upcoming'}


def asset_bytes(path, member=None):
    path = Path(path)
    if member is None:
        return path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        return archive.read(member)


def read_table(path, member=None):
    import pandas as pd
    return pd.read_csv(BytesIO(asset_bytes(path, member)))


def assets_exist(bundle, items):
    archives = {}
    try:
        for item in items:
            path = inside(bundle, item['path'])
            if not path.is_file():
                return False
            if item.get('member'):
                if path not in archives:
                    with zipfile.ZipFile(path) as archive:
                        archives[path] = set(archive.namelist())
                if item['member'] not in archives[path]:
                    return False
    except (OSError, zipfile.BadZipFile):
        return False
    return True


def _slug(value):
    return re.sub(r'[^a-z0-9]+', '_', str(value).lower()).strip('_')


def pack_section(bundle, section, items):
    """Validate all inputs, then atomically replace the section archive."""
    if section not in SECTIONS:
        raise ValueError('Unknown report section')
    bundle = Path(bundle).resolve()
    destination = bundle / 'reports' / f'{section}.zip'
    destination.parent.mkdir(parents=True, exist_ok=True)
    packed, entries = [], {}
    for item in items:
        path = Path(item['path'])
        path = path if path.is_absolute() else inside(bundle, path)
        payload = asset_bytes(path, item.get('member'))
        folders = [_slug(item[key]) for key in ('market', 'group', 'pair') if item.get(key)]
        suffix = {'csv': '.csv', 'image': '.png', 'plotly': '.json'}[item['kind']]
        stem = _slug(item['title']) or 'report'
        member = '/'.join([*folders, stem + suffix])
        counter = 2
        while member in entries:
            member = '/'.join([*folders, f'{stem}_{counter}{suffix}'])
            counter += 1
        entries[member] = payload
        packed.append({**item, 'path': f'reports/{section}.zip', 'member': member})
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.zip', delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for member, payload in sorted(entries.items()):
                info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, payload)
        with zipfile.ZipFile(temporary_path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f'Invalid {section} report archive')
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return packed


def remove_old_generations(bundle, section):
    """Remove only generated hash directories after the new archive/index exist."""
    if section not in SECTIONS:
        raise ValueError('Unknown report section')
    bundle = Path(bundle).resolve()
    parent = inside(bundle, f'reports/{section}')
    if parent != bundle / 'reports' / section:
        raise ValueError('Refusing report cleanup outside the section directory')
    removed = []
    if not parent.is_dir():
        return removed
    for generation in parent.iterdir():
        if not generation.is_dir() or not re.fullmatch('[a-f0-9]{16}', generation.name):
            continue
        if generation.is_symlink() or not generation.resolve().is_relative_to(parent):
            raise ValueError('Refusing cleanup of a linked report directory')
        files = list(generation.rglob('*'))
        if any(path.is_symlink() or not path.resolve().is_relative_to(generation.resolve()) for path in files):
            raise ValueError('Refusing cleanup of linked report assets')
        removed.extend(path.relative_to(bundle).as_posix() for path in files if path.is_file())
        shutil.rmtree(generation)
    if not any(parent.iterdir()):
        parent.rmdir()
    return removed


def compact_reports(root):
    """Migrate existing exports without recomputing their models or plots."""
    from .registry import load_registry, read_json, write_json
    changes = []
    root = Path(root)
    for model in load_registry(root)['models']:
        bundle = inside(root, model['directory'])
        index_path = bundle / 'reports/index.json'
        index = read_json(index_path)
        for name, section in index['sections'].items():
            if section['items'] and all(item.get('member') for item in section['items']):
                continue
            section['items'] = pack_section(bundle, name, section['items'])
            write_json(index_path, index)
            removed = remove_old_generations(bundle, name)
            changes.append(dict(model=model['id'], section=name, removed=removed))
    return changes
