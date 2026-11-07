"""Screen healthy expansion against existing data; no labels, roles or training inferred."""
import csv,hashlib,json
from pathlib import Path
from PIL import Image,ImageOps
from ml.inventory_field import BASE,ROOT,fingerprint

def dhash(im):
    pixels=list(im.convert('L').resize((9,8)).tobytes())
    return int(''.join('1' if pixels[y*9+x]>pixels[y*9+x+1] else '0' for y in range(8) for x in range(8)),2)

def screen():
    out=BASE/'healthy-expansion';target=out/'overlap-audit.json'
    if target.exists():raise ValueError('Output exists; preserve review evidence')
    rows=json.loads((out/'download-audit.json').read_text());old=json.loads((BASE/'download-audit.json').read_text())
    paths=set()
    for name in ('manifest.csv','source-v2-training.csv'):
        with (ROOT/'data'/name).open() as f:paths.update(ROOT/'data'/r['path'] for r in csv.DictReader(f))
    for name in ('pilot-field-v1','source-v2-historical-field'):
        paths.update(ROOT/r['path'] for r in json.loads((ROOT/'experiments'/name/'predictions.json').read_text()))
    for folder in ('web/samples','outputs','data/error-analysis'):
        paths.update(p for p in (ROOT/folder).rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    paths.update(Path(p) for p in ('/Users/pradiphapa/Downloads/images.jpeg','/Users/pradiphapa/Downloads/pngtree-green-tomato-leaves-psd-png-png-image_4609568.png'))
    paths.update(ROOT/'data'/r['path'] for r in old if r.get('path'))
    index=[];failures=[]
    for p in sorted(paths):
        name=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else 'external-user-check/'+p.name
        try:index.append(dict(path=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),**fingerprint(p)))
        except Exception as e:failures.append(dict(path=name,error=type(e).__name__))
    matches=[];within=[]
    for i,r in enumerate(rows):
        p=ROOT/'data'/r['path'];raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r['sha256']:raise ValueError('Changed expansion image')
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size
            center=im.crop((w//10,h//10,w-w//10,h-h//10))
            variants=[(f'rotation_{a}',dhash(im.rotate(a,expand=True))) for a in (0,90,180,270)]
            variants.append(('center_80_percent',dhash(center)))
        for prior in index:
            name,distance=min(((name,(value^int(prior['dhash'],16)).bit_count()) for name,value in variants),key=lambda v:v[1])
            exact=r['pixel_sha256']==prior['pixel_sha256']
            if exact or distance<=4:matches.append(dict(candidate_id=r['id'],candidate_sha256=r['sha256'],prior_path=prior['path'],prior_sha256=prior['sha256'],exact_pixels=exact,variant=name,distance=distance,status='exact_duplicate' if exact else 'pending_visual_review'))
        for other in rows[:i]:
            name,distance=min(((name,(value^int(other['dhash'],16)).bit_count()) for name,value in variants),key=lambda v:v[1])
            exact=r['pixel_sha256']==other['pixel_sha256']
            if exact or distance<=4:within.append(dict(first=r['id'],second=other['id'],first_sha256=r['sha256'],second_sha256=other['sha256'],exact_pixels=exact,variant=name,distance=distance,status='exact_duplicate' if exact else 'pending_visual_review'))
    report=dict(input_sha256=hashlib.sha256((out/'download-audit.json').read_bytes()).hexdigest(),prior_files=len(index),prior_inventory_sha256=hashlib.sha256(json.dumps(index,sort_keys=True).encode()).hexdigest(),failures=failures,prior_matches=matches,within_batch=within,training_ready=False,limitation='Whole-image/rotated/center-crop dHash is candidate screening only. Similarity may be false; absence of a match does not establish independent leaves. No role assignments or diagnoses.')
    target.write_text(json.dumps(report,indent=2));print(json.dumps(dict(prior_files=len(index),failures=len(failures),prior_pairs=len(matches),within_pairs=len(within),exact_prior=sum(r['exact_pixels'] for r in matches))))

if __name__=='__main__':screen()
