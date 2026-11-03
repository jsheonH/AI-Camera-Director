from pathlib import Path
import hashlib
from schemas import Candidate
from candidates.images import save_image


def validate_box(image, bbox):
    if len(bbox)!=4:
        raise ValueError('A subject box needs four coordinates.')
    l,t,r,b=map(float,bbox); w,h=image.size
    if not (0<=l<r<=w and 0<=t<b<=h):
        raise ValueError('Subject box must have positive size and lie inside the image.')
    return l,t,r,b


def generate_crop_candidates(image, source_id, bbox, output_dir):
    """Preserve original aspect ratio; retain whole subject, deduplicate crops."""
    w,h=image.size; l,t,r,b=validate_box(image,bbox)
    cx,cy=(l+r)/2,(t+b)/2
    boxes={(0,0,w,h)}
    for scale in (0.65,0.8,0.92):
        cw,ch=round(w*scale),round(h*scale)
        if min(cw,ch)<96 or r-l>cw or b-t>ch: continue
        for ax,ay in ((1/3,1/3),(2/3,1/3),(0.5,0.5),(1/3,2/3),(2/3,2/3)):
            # Feasible interval enforces no clipping, even when subject is near a boundary.
            x0=round(max(0,r-cw,min(l,w-cw,cx-ax*cw)))
            y0=round(max(0,b-ch,min(t,h-ch,cy-ay*ch)))
            box=(x0,y0,x0+cw,y0+ch)
            if box[0]<=l and box[1]<=t and box[2]>=r and box[3]>=b: boxes.add(box)
    results=[]
    for box in sorted(boxes):
        token=hashlib.sha256(f'{source_id}:{box}'.encode()).hexdigest()[:12]
        cid=f'crop-{token}'
        crop=image.crop(box)
        cb=[l-box[0],t-box[1],r-box[0],b-box[1]]
        results.append(Candidate(cid,source_id,'composition',save_image(crop,Path(output_dir)/f'{cid}.png'),
                                 {'crop_xyxy':list(box),'generator_version':'crop-v1'},cb))
    return results
