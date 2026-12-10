"""Freeze six roles only after documented review; natural-background-only final test."""
import argparse,csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from ml.audit_manifest import audit
from ml.pair_registry import exposed_groups
from ml.prepare_manifest import ROLES
LABELS={'healthy','early_blight','late_blight','septoria'}
UNKNOWN={'','unresolved','unknown','na','n/a','none','pending'}

def present(value):return str(value or '').strip().lower() not in UNKNOWN

def validate_reviewed(row):
    required = ('source', 'sha256', 'path', 'source_url', 'license', 'grouping_evidence',
                'label_evidence', 'reviewer', 'review_date', 'review_capture_group')
    if any(not present(row.get(key)) for key in required):
        raise ValueError('Missing provenance/review evidence: ' + row['id'])
    if (row.get('grouping_review'), row.get('label_decision'), row.get('overlap_review')) != ('approved', 'keep', 'approved'):
        raise ValueError('Unapproved review: ' + row['id'])
    if row.get('review_status') != 'pending_capture_provenance':
        raise ValueError('Quarantined/excluded image: ' + row['id'])
    if row['label'] not in LABELS or row['domain'] not in {'natural_background', 'staged_plain'}:
        raise ValueError('Unsupported label/domain')
    if not any(present(row.get(key)) for key in ('plant_id', 'session_id', 'site_id', 'physical_capture_group')):
        raise ValueError('Unresolved physical grouping: ' + row['id'])


def capture_groups(rows):
    """Join known links before removing ineligible rows that may connect two photos."""
    if not rows:
        raise ValueError('Empty review manifest')
    ids = [row['id'] for row in rows]
    if any(not present(key) for key in ids) or len(set(ids)) != len(ids):
        raise ValueError('Missing or duplicate IDs')
    parent = {key: key for key in ids}
    seen = {}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in rows:
        for field in ('review_capture_group', 'sha256', 'path', 'plant_id', 'session_id', 'site_id',
                      'original_scene_group', 'physical_capture_group', 'cross_source_group', 'review_component'):
            if not present(row.get(field)):
                continue
            source = row['source'] if field in ('plant_id', 'session_id', 'site_id', 'original_scene_group') else ''
            key = (field, source, row[field].strip())
            other = seen.setdefault(key, row['id'])
            parent[root(row['id'])] = root(other)

    components = defaultdict(list)
    for key in ids:
        components[root(key)].append(key)
    names = {key: 'capture:' + hashlib.sha256('|'.join(sorted(members)).encode()).hexdigest()[:24]
             for key, members in components.items()}
    return {key: names[root(key)] for key in ids}


def group_reviewed(rows):
    for row in rows:
        validate_reviewed(row)
    groups = capture_groups(rows)
    if exposed_groups(rows, groups):
        raise ValueError('A model-exposed group is present. Export verified images again before splitting.')
    return [dict(row, group=groups[row['id']]) for row in rows]

def check_splits(rows):
    identities={}
    for r in rows:
        if r.get('role') not in dict(ROLES):raise ValueError('Invalid/unassigned role')
        if r['role']=='test' and r['domain']!='natural_background':raise ValueError('Non-field final test')
        for kind in ('group','sha256','path'):
            key=(kind,r[kind]);old=identities.setdefault(key,r['role'])
            if old!=r['role']:raise ValueError(kind+' leakage')
    regrouped=group_reviewed(rows)
    roles=defaultdict(set)
    for r in regrouped:roles[r['group']].add(r['role'])
    if any(len(v)>1 for v in roles.values()):raise ValueError('Physical/session leakage')

def split(rows,seed='field-v1',minimums=None):
    grouped=group_reviewed(rows);components=defaultdict(list)
    for r in grouped:components[r['group']].append(r)
    output=[]
    for group,members in sorted(components.items()):
        eligible=all(r['domain']=='natural_background' for r in members)
        choices=[(k,v) for k,v in ROLES if eligible or k!='test'];total=sum(v for k,v in choices)
        value=int(hashlib.sha256((seed+':'+group).encode()).hexdigest(),16)/2**256*total
        cumulative=0
        for role,fraction in choices:
            cumulative+=fraction
            if value<cumulative:break
        output.extend(dict(r,role=role) for r in members)
    check_splits(output)
    for role,_ in ROLES:
        if {r['label'] for r in output if r['role']==role}!=LABELS:raise ValueError('Insufficient class coverage in '+role+'; revise data/protocol before fitting')
    for role,limits in (minimums or {}).items():
        field=[r for r in output if r['role']==role and r['domain']=='natural_background']
        if len(field)<limits['total'] or sum(r['label']=='healthy' for r in field)<limits['healthy']:raise ValueError('Field quota shortfall: '+role)
    return sorted(output,key=lambda r:r['id'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('output',type=Path);p.add_argument('--root',type=Path,default=Path('data'));p.add_argument('--seed',default='field-v1');p.add_argument('--config',type=Path,default=Path('configs/field-data.json'));a=p.parse_args()
    if a.output.exists() or a.output.with_suffix('.audit.json').exists():raise SystemExit('Output exists; preserve frozen roles')
    try:
        config=json.loads(a.config.read_text());rows=split(list(csv.DictReader(a.manifest.open())),a.seed,config['field_minimum_targets']);report=audit(rows,a.root)
        if not report['passes']:raise ValueError(str(report['errors']))
    except ValueError as e:raise SystemExit('No split written: '+str(e))
    report.update(input_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),seed=a.seed,source_class_role_counts=[dict(source=s,label=l,role=k,count=n) for (s,l,k),n in sorted(Counter((r['source'],r['label'],r['role']) for r in rows).items())])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report['output_sha256']=hashlib.sha256(a.output.read_bytes()).hexdigest()
    a.output.with_suffix('.audit.json').write_text(json.dumps(report,indent=2));print('Frozen six-role manifest and audit written')
