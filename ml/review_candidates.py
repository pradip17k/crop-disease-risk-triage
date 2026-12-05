"""Offline candidate reviewer. Store decisions separately from the original CSV and images."""
import argparse
import csv
import hashlib
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps
from ml.pair_registry import exposed_groups
from ml.make_field_splits import capture_groups, present, validate_reviewed


DEFAULT_MANIFEST = Path('data/field-development/review-v1/candidates.csv')
TEXT_FIELDS = {
    'reviewer': 'Reviewer',
    'label_evidence': 'Label evidence or rejection reason',
    'plant_id': 'Plant ID within source',
    'session_id': 'Session ID within source',
    'site_id': 'Site ID within source',
    'cross_source_group': 'Shared ID for linked sources',
    'grouping_evidence': 'Evidence for capture grouping',
}
DECISIONS = {'Pending': 'pending', 'Confirm publisher label': 'keep', 'Reject image': 'drop'}


def priority_healthy(row):
    return row['label'] == 'healthy' and row['domain'] == 'natural_background'


def review_state(row):
    if row.get('label_decision') == 'drop':
        return 'rejected'
    try:
        validate_reviewed(row)
    except ValueError:
        return 'pending'
    return 'verified'


def progress_counts(rows):
    counts = {group: dict(verified=0, rejected=0, pending=0)
              for group in ('all', 'healthy_natural_background')}
    for row in rows:
        state = review_state(row)
        counts['all'][state] += 1
        if priority_healthy(row):
            counts['healthy_natural_background'][state] += 1
    return counts


def read_photo(row, root):
    path = (root / row['path']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Image is outside the data folder.')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError('Image checksum has changed.')
    with Image.open(io.BytesIO(raw)) as photo:
        return ImageOps.exif_transpose(photo).convert('RGB')


class ReviewQueue:
    def __init__(self, manifest, database, root, *, read_only=False):
        self.root = root
        raw = manifest.read_bytes()
        with io.StringIO(raw.decode('utf-8-sig'), newline='') as stream:
            rows = list(csv.DictReader(stream))
        capture_groups(rows)  # Also checks for unique IDs before opening the log.
        rows.sort(key=lambda row: (not priority_healthy(row), row['label'] != 'healthy'))
        self.original = {row['id']: row for row in rows}
        if read_only and not database.exists():
            self.db = None
            self.by_id = {key: dict(row) for key, row in self.original.items()}
            self.versions = {}
            self.rows = list(self.by_id.values())
            return
        if read_only:
            self.db = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
        else:
            database.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(database)
        try:
            digest = hashlib.sha256(raw).hexdigest()
            if not read_only:
                with self.db:
                    self.db.execute('CREATE TABLE IF NOT EXISTS dataset (id INTEGER PRIMARY KEY, digest TEXT NOT NULL)')
                    self.db.execute('CREATE TABLE IF NOT EXISTS edits '
                                    '(image_id TEXT, revision INTEGER, payload TEXT, PRIMARY KEY(image_id, revision))')
                    self.db.execute('INSERT OR IGNORE INTO dataset VALUES (1, ?)', (digest,))
            if self.db.execute('SELECT digest FROM dataset WHERE id=1').fetchone() != (digest,):
                raise ValueError('The review log belongs to another manifest version. Choose its original manifest or a new log.')
            self.by_id, self.versions, _ = self._snapshot()
            self.rows = list(self.by_id.values())
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.db is not None:
            self.db.close()

    def _snapshot(self):
        """Replay committed decisions from one SQLite read snapshot of this manifest's log."""
        by_id = {key: dict(row) for key, row in self.original.items()}
        versions = {}
        edit_count = 0
        for image_id, revision, payload in self.db.execute('SELECT image_id, revision, payload FROM edits ORDER BY revision'):
            by_id[image_id].update(json.loads(payload))
            versions[image_id] = revision
            edit_count += 1
        return by_id, versions, edit_count

    def save(self, image_id, fields, decision, grouping_checked, overlap_checked):
        updates = {key: fields.get(key, '').strip() for key in TEXT_FIELDS}
        if decision not in DECISIONS.values() or not present(updates['reviewer']):
            raise ValueError('Choose a review decision and enter your name.')
        if decision in ('keep', 'drop') and not present(updates['label_evidence']):
            raise ValueError('Enter the evidence for the source label or a reason to reject this image.')
        row = self.original[image_id]
        if decision == 'keep':
            if row.get('review_status') != 'pending_capture_provenance':
                raise ValueError('This image was quarantined upstream.')
            read_photo(row, self.root)  # Recheck bytes and decodability at confirmation.
        if grouping_checked:
            has_group = any(present(updates[key]) for key in ('plant_id', 'session_id', 'site_id'))
            if not present(updates['grouping_evidence']) or not (has_group or present(row.get('physical_capture_group'))):
                raise ValueError('Verified grouping needs a documented plant, session, site or physical group and evidence.')
        updates.update(label_decision=decision, grouping_review='approved' if grouping_checked else 'pending',
                       overlap_review='approved' if overlap_checked else 'pending', review_date=date.today().isoformat())
        revision = self.versions.get(image_id, 0) + 1
        try:
            with self.db:
                self.db.execute('INSERT INTO edits VALUES (?, ?, ?)', (image_id, revision, json.dumps(updates)))
        except sqlite3.IntegrityError as error:
            raise ValueError('Another reviewer updated this image. Reopen the review log before editing it.') from error
        self.by_id[image_id].update(updates)
        self.versions[image_id] = revision

    def export(self, output):
        snapshot, _, edit_count = self._snapshot()
        rows = list(snapshot.values())
        # Even a rejected or unfinished row can connect an approved plant to an approved session.
        groups = capture_groups(rows)
        blocked = exposed_groups(rows, groups)
        verified = []
        for row in rows:
            if groups[row['id']] in blocked:
                continue
            if (row.get('label_decision'), row.get('grouping_review'), row.get('overlap_review')) != ('keep', 'approved', 'approved'):
                continue
            validate_reviewed(row)
            read_photo(row, self.root)
            verified.append(dict(row, review_component=groups[row['id']]))
        if not verified:
            raise ValueError('No verified images to export. Confirm labels, grouping and overlap review first.')
        output.parent.mkdir(parents=True, exist_ok=True)
        # Publish the complete file once, without replacing another frozen export.
        stream = NamedTemporaryFile(mode='w', dir=output.parent, encoding='utf-8', newline='', delete=False)
        temp = Path(stream.name)
        try:
            with stream:
                writer = csv.DictWriter(stream, fieldnames=list(verified[0]))
                writer.writeheader()
                writer.writerows(verified)
            # Image checks may take time. Lock only while comparing the append-only log
            # and publishing so a concurrent rejection cannot slip into the frozen file.
            with self.db:
                self.db.execute('BEGIN IMMEDIATE')
                if self.db.execute('SELECT COUNT(*) FROM edits').fetchone()[0] != edit_count:
                    raise ValueError('Review decisions changed during export. Run the export again.')
                os.link(temp, output)
        finally:
            temp.unlink()
        return len(verified)


def show_queue(queue):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import ImageTk

    try:
        window = tk.Tk()
    except tk.TclError as error:
        raise ValueError('Open the reviewer in a graphical desktop session. Verified export can run without a display.') from error
    window.title('Tomato candidate review')
    body = ttk.Frame(window, padding=12)
    body.pack(fill='both', expand=True)
    position = tk.StringVar()
    ttk.Label(body, textvariable=position).grid(row=0, column=0, columnspan=2, sticky='w')
    preview = ttk.Label(body, anchor='center', wraplength=380)
    preview.grid(row=1, column=0, sticky='nsew', padx=(0, 12))
    form = ttk.Frame(body)
    form.grid(row=1, column=1, sticky='nsew')
    body.columnconfigure(1, weight=1)
    form.columnconfigure(1, weight=1)
    source_url = tk.StringVar()
    ttk.Label(form, text='Publisher reference').grid(row=0, column=0, sticky='w')
    ttk.Entry(form, textvariable=source_url, state='readonly', width=42).grid(row=0, column=1, sticky='ew')
    fields = {}
    for line, (key, title) in enumerate(TEXT_FIELDS.items(), 1):
        fields[key] = tk.StringVar()
        ttk.Label(form, text=title).grid(row=line, column=0, sticky='w')
        ttk.Entry(form, textvariable=fields[key]).grid(row=line, column=1, sticky='ew', pady=3)
    action, grouping, overlap = tk.StringVar(), tk.BooleanVar(), tk.BooleanVar()
    line = len(fields) + 1
    ttk.Label(form, text='Label decision').grid(row=line, column=0, sticky='w')
    ttk.Combobox(form, textvariable=action, values=list(DECISIONS), state='readonly').grid(row=line, column=1, sticky='ew')
    ttk.Checkbutton(form, text='I verified the capture grouping evidence', variable=grouping).grid(row=line+1, columnspan=2, sticky='w')
    ttk.Checkbutton(form, text='I checked prior-image overlap and cleared this photo', variable=overlap).grid(row=line+2, columnspan=2, sticky='w')
    nav = ttk.Frame(body)
    nav.grid(row=2, columnspan=2, sticky='ew', pady=(10, 0))
    feedback = tk.StringVar()
    ttk.Label(body, textvariable=feedback).grid(row=3, columnspan=2, sticky='w')
    index = next((i for i, row in enumerate(queue.rows) if review_state(row) == 'pending'), 0)
    reviewer = ''

    def display():
        row = queue.rows[index]
        counts = progress_counts(queue.rows)['all']
        window.title(f"Tomato candidate review · {counts['verified']} verified · {counts['rejected']} rejected · {counts['pending']} pending")
        position.set(f"{index + 1} of {len(queue.rows)}   |   Publisher label: {row['label']}   |   {row['domain']}\n{row['id']}")
        source_url.set(row.get('source_url', ''))
        for key, value in fields.items():
            value.set(row.get(key, '') or (reviewer if key == 'reviewer' else ''))
        action.set(next((title for title, value in DECISIONS.items() if value == row.get('label_decision')), 'Pending'))
        grouping.set(row.get('grouping_review') == 'approved')
        overlap.set(row.get('overlap_review') == 'approved')
        try:
            photo = read_photo(row, queue.root)
            photo.thumbnail((470, 440), Image.Resampling.LANCZOS)
            preview.photo = ImageTk.PhotoImage(photo)
            preview.configure(image=preview.photo, text='')
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            preview.configure(image='', text=f'Photo unavailable\n{error}')
            preview.photo = None
        previous.state(['disabled'] if index == 0 else ['!disabled'])
        following.state(['disabled'] if index == len(queue.rows) - 1 else ['!disabled'])

    def inspect_original():
        row = queue.rows[index]
        try:
            photo = read_photo(row, queue.root)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            messagebox.showerror('Photo unavailable', str(error), parent=window)
            return
        detail = tk.Toplevel(window)
        detail.title(row['id'])
        canvas = tk.Canvas(detail, width=min(photo.width, 900), height=min(photo.height, 650),
                           scrollregion=(0, 0, photo.width, photo.height))
        xscroll = ttk.Scrollbar(detail, orient='horizontal', command=canvas.xview)
        yscroll = ttk.Scrollbar(detail, orient='vertical', command=canvas.yview)
        canvas.configure(xscrollcommand=xscroll.set, yscrollcommand=yscroll.set)
        canvas.grid(row=0, column=0, sticky='nsew')
        xscroll.grid(row=1, column=0, sticky='ew')
        yscroll.grid(row=0, column=1, sticky='ns')
        detail.columnconfigure(0, weight=1)
        detail.rowconfigure(0, weight=1)
        canvas.photo = ImageTk.PhotoImage(photo)
        canvas.create_image(0, 0, anchor='nw', image=canvas.photo)

    def move(offset):
        nonlocal index
        index = max(0, min(len(queue.rows) - 1, index + offset))
        display()

    def save():
        nonlocal reviewer
        row = queue.rows[index]
        try:
            queue.save(row['id'], {key: var.get() for key, var in fields.items()},
                       DECISIONS[action.get()], grouping.get(), overlap.get())
        except (OSError, ValueError, sqlite3.Error, Image.DecompressionBombError) as error:
            messagebox.showerror('Review could not be saved', str(error), parent=window)
            return
        reviewer = fields['reviewer'].get()
        feedback.set(f"Saved {row['label_decision']} for {row['id']}.")
        move(1)

    previous = ttk.Button(nav, text='Previous', command=lambda: move(-1))
    previous.pack(side='left')
    following = ttk.Button(nav, text='Next without saving', command=lambda: move(1))
    following.pack(side='left', padx=6)
    ttk.Button(nav, text='Inspect full size', command=inspect_original).pack(side='left')
    ttk.Button(nav, text='Save and continue', command=save).pack(side='right')
    display()
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', nargs='?', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--root', type=Path, default=Path('data'))
    parser.add_argument('--database', type=Path, default=Path('outputs/candidate-review.sqlite3'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--export', type=Path, help='Write a new verified-only CSV instead of opening the viewer.')
    mode.add_argument('--status', action='store_true', help='Count saved review decisions without creating a log or opening photos.')
    args = parser.parse_args()
    try:
        with closing(ReviewQueue(args.manifest, args.database, args.root, read_only=args.status)) as queue:
            if args.status:
                counts = progress_counts(queue.rows)
                config = Path(__file__).resolve().parents[1] / 'configs/field-data.json'
                targets = json.loads(config.read_text())['field_minimum_targets']
                required = sum(role['healthy'] for role in targets.values())
                groups = capture_groups(queue.rows)
                blocked = exposed_groups(queue.rows, groups)
                potential = [row for row in queue.rows if priority_healthy(row)
                             and groups[row['id']] not in blocked and review_state(row) != 'rejected']
                counts['healthy_field_collection'] = {
                    'minimum_before_training': required,
                    'verified_outside_study': sum(review_state(row) == 'verified' for row in potential),
                    'minimum_more_if_all_pending_pass': max(0, required - len(potential))
                }
                print(json.dumps(counts, indent=2))
            elif args.export:
                count = queue.export(args.export)
                print(f'Exported {count} verified images. Excluded {len(queue.rows) - count} incomplete, rejected or study-linked images.')
            else:
                show_queue(queue)
    except (OSError, ValueError, ImportError, sqlite3.Error, Image.DecompressionBombError) as error:
        parser.exit(1, f'Review unavailable: {error}\n')


if __name__ == '__main__':
    main()
