from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageEnhance
from schemas import Candidate
from candidates.images import save_image

PRESETS=[('original',1,1,1,0),('soft',1.04,.85,.9,0),('crisp',1,1.2,1.05,0),
         ('bright',1.15,1,1,0),('moody',.85,1.1,.9,0),('muted',1,1,.65,0),
         ('vivid',1,1,1.3,0),('warm',1,1,1,.08),('cool',1,1,1,-.08),
         ('warm-soft',1.06,.9,.9,.05),('cool-crisp',1,1.15,1.05,-.05)]

def generate_color_candidates(image, source_id, output_dir):
    results=[]
    for name,brightness,contrast,saturation,warmth in PRESETS:
        im=ImageEnhance.Brightness(image).enhance(brightness)
        im=ImageEnhance.Contrast(im).enhance(contrast)
        im=ImageEnhance.Color(im).enhance(saturation)
        arr=np.asarray(im,dtype=float)/255
        arr=arr+np.array([warmth,0,-warmth])
        im=Image.fromarray(np.uint8(np.clip(arr,0,1)*255))
        token=hashlib.sha256(f'{source_id}:{name}'.encode()).hexdigest()[:12]
        cid=f'color-{token}'
        results.append(Candidate(cid,source_id,'color',save_image(im,Path(output_dir)/f'{cid}.png'),
          {'brightness':brightness,'contrast':contrast,'saturation':saturation,'warmth':warmth,
           'preset':name,'generator_version':'color-v1'}))
    return results
