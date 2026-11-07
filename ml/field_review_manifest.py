"""Prepare an auditable review queue; no inferred physical IDs or automatic label approval."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path

def build(source, output):
    raw=source.read_bytes(); rows=list(csv.DictReader(raw.decode().splitlines()))
    candidates=[r for r in rows if r['review_status']=='pending_capture_provenance']
    if output.exists():raise ValueError('Output exists; preserve completed review decisions')
    review=[]
    for r in candidates:
        review.append(dict(r,plant_id='',session_id='',site_id='',cross_source_group='',grouping_evidence='',grouping_review='pending',label_decision='pending',label_evidence='',reviewer='',review_date='',overlap_review='pending'))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
    report=dict(dataset_version='review-'+hashlib.sha256(raw).hexdigest()[:16],input_sha256=hashlib.sha256(raw).hexdigest(),rows=len(review),source_class_domain_counts=[dict(source=s,label=l,domain=d,count=n) for (s,l,d),n in sorted(Counter((r['source'],r['label'],r['domain']) for r in review).items())],healthy_review_rows=sum(r['label']=='healthy' for r in review),physical_ids_supplied=0,ready_for_splits=False,reason='Pending grouping, label evidence and prior-overlap sign-off. Expansion batch remains separate.')
    output.with_suffix('.version.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args();print(json.dumps(build(a.source,a.output),indent=2))
