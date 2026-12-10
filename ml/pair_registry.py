"""Exclude photos exposed by local screening or background studies, including linked groups."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / 'outputs/background-study.sqlite3'


def record_pair(record):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, sort_keys=True, allow_nan=False)
    with closing(sqlite3.connect(LOG)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS comparisons (payload TEXT PRIMARY KEY)')
        db.execute('INSERT OR IGNORE INTO comparisons VALUES (?)', (payload,))


def exposed_groups(rows, groups):
    hashes, plants, sessions = set(), set(), set()
    from ml.field_collection import DATABASE
    if LOG.exists():
        with closing(sqlite3.connect(LOG.as_uri() + '?mode=ro', uri=True)) as db:
            for (payload,) in db.execute('SELECT payload FROM comparisons'):
                record = json.loads(payload)
                hashes.update(record[view]['sha256'] for view in ('natural', 'plain'))
                plants.add(record['plant_id'].casefold())
                sessions.add(record['session_id'].casefold())
    if DATABASE.exists():
        # Resolve all live collection links, including photos added after a snapshot.
        from ml.make_field_splits import capture_groups
        with closing(sqlite3.connect(DATABASE.as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('BEGIN')
            # Older installations have only the per-capture exposed flag.
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scored_photos'").fetchone():
                hashes.update(digest for (digest,) in db.execute('SELECT sha256 FROM scored_photos'))
            db.row_factory = sqlite3.Row
            captures = [dict(row, source='local-field') for row in db.execute(
                'SELECT id,id AS sha256,plant_id,session_id,exposed FROM captures')]
        if captures:
            linked = capture_groups(captures)
            blocked = {linked[r['id']] for r in captures if r['exposed'] or r['id'] in hashes
                       or r['plant_id'] in plants or r['session_id'] in sessions}
            for r in captures:
                if linked[r['id']] in blocked:
                    hashes.add(r['id'])
                    plants.add(r['plant_id'])
                    sessions.add(r['session_id'])
    return {groups[row['id']] for row in rows
            if row['sha256'] in hashes
            or (row.get('plant_id') or '').strip().casefold() in plants
            or (row.get('session_id') or '').strip().casefold() in sessions}
