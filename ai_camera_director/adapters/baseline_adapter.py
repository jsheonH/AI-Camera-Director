"""Provisional integration baselines. A should replace/approve these methods."""
from pathlib import Path
import numpy as np
from PIL import Image
from candidates.images import save_image
from schemas import Candidate


class BaselineAdapter:
    label='Provisional baselines · awaiting A'

    def composition_baseline(self,candidates):
        # Closest subject center to any thirds intersection; favor larger image on ties.
        def error(c):
            with Image.open(c.image_path) as im: w,h=im.size
            l,t,r,b=c.subject_bbox; x,y=(l+r)/(2*w),(t+b)/(2*h)
            return (min((x-a)**2+(y-d)**2 for a in (1/3,2/3) for d in (1/3,2/3)),-w*h)
        return min(candidates,key=error)

    def color_baseline(self,image,source_id,output_dir):
        # Fixed RGB statistics transfer. Explicitly not a Lab/Reinhard implementation.
        arr=np.asarray(image,dtype=float)/255
        mean=arr.mean(axis=(0,1)); std=arr.std(axis=(0,1))
        target_mean=np.array([.58,.51,.44]); target_std=np.array([.20,.19,.18])
        out=(arr-mean)/np.maximum(std,.04)*target_std+target_mean
        im=Image.fromarray(np.uint8(np.clip(out,0,1)*255))
        cid=f'baseline-color-{source_id}'
        return Candidate(cid,source_id,'color',save_image(im,Path(output_dir)/f'{cid}.png'),
                         {'method':'fixed-rgb-statistics-v1','target_mean':target_mean.tolist(),
                          'target_std':target_std.tolist()})
