"""Check resolution, exposure, edge detail and signs of an edited cutout.

These image-level heuristics measure capture quality. They cannot identify the
crop or establish whether the photographed subject is a leaf.
"""
MIN_SIDE = 128


def capture_issue(image):
    """Give one actionable retake reason using provisional image-quality heuristics."""
    import numpy as np

    if min(image.size) < MIN_SIDE:
        return (f'The resolution is too low ({image.width} × {image.height} pixels). '
                f'Retake the original photo with at least {MIN_SIDE} pixels on each side.')
    cutout = check_cutout(image)
    if cutout:
        return cutout
    gray = np.asarray(image.convert('L').resize((128, 128)), dtype=float)
    brightness = gray.mean()
    if brightness < 35:
        return 'The photo is too dark. Retake it in brighter, even light.'
    if brightness > 225:
        return 'The photo is too bright. Move away from glare and retake it in even light.'

    # Weak local contrast or very little fine edge detail can indicate defocus.
    detail = (np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()) / 2
    laplacian = (gray[1:-1, :-2] + gray[1:-1, 2:] + gray[:-2, 1:-1] + gray[2:, 1:-1]
                 - 4 * gray[1:-1, 1:-1])
    if detail < 2 or laplacian.std() < 4:
        return 'The photo appears blurry or lacks clear leaf detail. Hold steady, tap the leaf to focus, and retake it.'
    return None

def alternating_border(pixels):
    # Neutral, near-flat alternating bands; plain backgrounds must not trigger.
    if len(pixels)<64:return False
    gray=[]
    for pixel in pixels:
        rgb=pixel[:3]
        if max(rgb)-min(rgb)>4:return False
        gray.append(sum(rgb)/3)
    low,high=min(gray),max(gray)
    if low<140 or not 8<=high-low<=80:return False
    midpoint=(low+high)/2
    clusters=[[v for v in gray if v<=midpoint],[v for v in gray if v>midpoint]]
    if any(not c or max(c)-min(c)>6 for c in clusters):return False
    gray=[low if v<=midpoint else high for v in gray]
    runs=[];last=gray[0];length=0
    for value in gray:
        if value==last:length+=1
        else:runs.append((last,length));last=value;length=1
    runs.append((last,length))
    if len(runs)<7:return False
    middle=runs[1:-1];levels=sorted({v for v,n in middle})
    if len(levels)!=2 or not 8<=levels[1]-levels[0]<=80 or levels[0]<140:return False
    widths=[n for v,n in middle];typical=sorted(widths)[len(widths)//2]
    if not 4<=typical<=80 or max(widths)-min(widths)>2:return False
    return all(middle[i][0]!=middle[i-1][0] for i in range(1,len(middle)))

def check_cutout(image):
    w, h = image.size
    if image.mode == 'RGB' and 'transparency' not in image.info:
        # Camera JPEGs have no alpha channel. Inspect their RGB borders directly.
        border_image = image
    else:
        border_image = image.convert('RGBA')
        alpha = border_image.getchannel('A').histogram()
        if sum(alpha[:250]) / (w * h) > .15:
            return 'This image has a substantial transparent background and may be a cutout. Use an original camera photograph of a leaf.'
    ratio = min(1, 512 / max(w, h))
    if ratio < 1:
        border_image = border_image.resize((max(1, round(w * ratio)), max(1, round(h * ratio))))
    w, h = border_image.size
    pixel = border_image.load()
    lines = [[pixel[x, y] for x in range(w)] for y in (0, h - 1)]
    lines += [[pixel[x, y] for y in range(h)] for x in (0, w - 1)]
    if sum(alternating_border(line) for line in lines)>=2:
        return 'A regular checkerboard background suggests an edited cutout. Use an original photograph with a natural background; no disease inference was performed.'
    return None
