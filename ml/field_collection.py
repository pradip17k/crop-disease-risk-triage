"""Private local photo collection and independent first-label records."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path

from tempfile import NamedTemporaryFile
from ml.make_field_splits import LABELS, capture_groups, present
from ml.pair_registry import exposed_groups

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / 'outputs/field-collection.sqlite3'


@contextmanager
def connect():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS captures (
            id TEXT PRIMARY KEY, plant_id TEXT NOT NULL, session_id TEXT NOT NULL,
            day TEXT NOT NULL, photo BLOB NOT NULL, mime TEXT NOT NULL,
            label TEXT, reviewer TEXT, evidence TEXT, reviewed_on TEXT, exposed INTEGER DEFAULT 0)""")
        yield db


def field(data, key, limit=100):
    value = data.get(key)
    if not isinstance(value, str) or not present(value) or len(value) > limit:
        raise ValueError('Enter a valid ' + key.replace('_', ' '))
    return value.strip()


def require_fresh(digests):
    digests = set(digests)
    for manifest in ('data/source-v2-training.csv', 'data/field-development/review-v1/candidates.csv'):
        with (ROOT / manifest).open(newline='') as stream:
            if any(row['sha256'] in digests for row in csv.DictReader(stream)):
                raise ValueError('Use new photos outside the existing model and candidate cohorts.')
    for filename in ('web/samples/credits.json', 'experiments/source-v2-historical-field/predictions.json'):
        if any(row['sha256'] in digests for row in json.loads((ROOT / filename).read_text())):
            raise ValueError('Use fresh captures outside the demo and historical field photos.')
    if any(hashlib.sha256(path.read_bytes()).hexdigest() in digests for path in (ROOT / 'web/field-errors').glob('*.jpg')):
        raise ValueError('Use a fresh field photo outside the historical gallery.')


def collect(data):
    from PIL import Image
    if data.get('crop') != 'Tomato':
        raise ValueError('Only tomato captures are supported.')
    plant, session = [field(data, key).casefold() for key in ('plant_id', 'session_id')]
    day = date.fromisoformat(field(data, 'date')).isoformat()
    if not isinstance(data.get('image'), str):
        raise ValueError('Select a photo.')
    raw = base64.b64decode(data['image'], validate=True)
    if len(raw) > 5 * 1024 * 1024:
        raise ValueError('Use a photo up to 5 MiB.')
    try:
        with Image.open(io.BytesIO(raw), formats=('JPEG','PNG','WEBP')) as im:
            if im.width * im.height > 20_000_000 or min(im.size) < 128 or getattr(im, 'is_animated', False):
                raise ValueError('Use a still photo of at least 128 pixels per side and at most 20 megapixels.')
            mime = Image.MIME[im.format]
            im.load()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError('Unreadable or oversized photo.') from error
    key = hashlib.sha256(raw).hexdigest()
    require_fresh([key])
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        existing = db.execute('SELECT day FROM captures WHERE session_id=? LIMIT 1', (session,)).fetchone()
        if existing and existing['day'] != day:
            raise ValueError('That session ID already belongs to a different date.')
        inserted = db.execute('INSERT OR IGNORE INTO captures(id,plant_id,session_id,day,photo,mime) VALUES (?,?,?,?,?,?)',
                              (key,plant,session,day,raw,mime)).rowcount
        row = db.execute('SELECT plant_id,session_id FROM captures WHERE id=?', (key,)).fetchone()
        if tuple(row) != (plant,session):
            raise ValueError('Identical photo already saved under another plant or session.')
    return {'id':key,'added':bool(inserted)}


def inventory():
    with connect() as db:
        rows = list(map(dict, db.execute('SELECT id,plant_id,session_id,day,label FROM captures ORDER BY rowid DESC')))
    links = [dict(row, source='local-field', sha256=row['id']) for row in rows]
    groups = capture_groups(links) if links else {}
    blocked = exposed_groups(links, groups) if links else set()
    sizes = Counter(groups.values())
    available = {label: set() for label in sorted(LABELS)}
    for row in rows:
        group = groups[row['id']]
        row['group_exposed'] = group in blocked
        row['group_photos'] = sizes[group]
        if not row['group_exposed'] and row['label'] in LABELS:
            available[row['label']].add(group)
    labels = Counter(row['label'] for row in rows)
    coverage = dict(groups=len(sizes), exposed_groups=len(blocked), pending=labels[None],
                    uncertain=labels['uncertain'], by_label={
                        label: dict(photos=labels[label], unrevealed_groups=len(available[label]))
                        for label in available})
    return dict(photos=rows, plants=len({r['plant_id'] for r in rows}),
                sessions=len({r['session_id'] for r in rows}), coverage=coverage)


def review(data):
    label = field(data, 'label')
    if label not in LABELS | {'uncertain'}:
        raise ValueError('Unsupported reference label.')
    values = (label, field(data,'reviewer'), field(data,'evidence',1000), date.today().isoformat(), field(data,'id'))
    with connect() as db:
        if not db.execute('UPDATE captures SET label=?,reviewer=?,evidence=?,reviewed_on=? WHERE id=? AND label IS NULL', values).rowcount:
            raise ValueError('Capture missing or its first review is already saved. Refresh the collection.')
    return dict(label=label)


def record_scored_photo(digest):
    """Keep just the identity of an image whose model scores are being released."""
    with connect() as db:
        db.execute('CREATE TABLE IF NOT EXISTS scored_photos (sha256 TEXT PRIMARY KEY) WITHOUT ROWID')
        db.execute('INSERT OR IGNORE INTO scored_photos VALUES (?)', (digest,))


def photo(key, *, require_review=False):
    with connect() as db:
        row = db.execute('SELECT photo,mime,label FROM captures WHERE id=?', (key,)).fetchone()
        if not row:
            raise ValueError('Unknown capture.')
        if require_review and row['label'] is None:
            raise ValueError('Save an independent reference label or uncertain decision first.')
        return row['photo'], row['mime']


def snapshot(output):
    # Include unlabelled and exposed rows so the reviewer retains all grouping links.
    with connect() as db:
        records = db.execute('SELECT * FROM captures ORDER BY id')
        directory = ROOT / 'data/local-captures'
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for r in records:
            key = r['id']
            target = directory / key
            if not target.exists():
                with NamedTemporaryFile(dir=directory, delete=False) as f:
                    f.write(r['photo'])
                Path(f.name).replace(target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != key:
                raise ValueError('Capture checksum mismatch.')
            rows.append(dict(id='local:'+key, source='local-field', path='local-captures/'+key, sha256=key,
                source_url='local-field:'+key, license='Local project use only', label=r['label'] or 'unreviewed',
                domain='natural_background', plant_id=r['plant_id'], session_id=r['session_id'],
                review_capture_group='local:'+key, review_status='pending_capture_provenance', role='unassigned',
                label_decision='keep' if r['label'] in LABELS else 'pending', reviewer=r['reviewer'] or '',
                review_date=r['reviewed_on'] or '', label_evidence=r['evidence'] or '',
                grouping_review='pending', overlap_review='pending', grouping_evidence=''))
    if not rows:
        raise ValueError('No photos collected yet.')
    # Preserve original physical links if a reviewer later refines a display ID.
    groups = capture_groups(rows)
    for row in rows:
        row['review_capture_group'] = groups[row['id']]
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode='w', dir=output.parent, newline='', delete=False)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.link(stream.name, output)
    finally:
        Path(stream.name).unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    snapshot(parser.parse_args().snapshot)
