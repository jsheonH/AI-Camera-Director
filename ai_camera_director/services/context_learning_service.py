"""Regularized nonlinear/context residual over the backwards-compatible ranker."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from PIL import Image

KINDS=('full_body','half_body','close_portrait','object','unknown')
SCHEMA='context-residual-v1'

@lru_cache(maxsize=2048)
def candidate_context(path,mtime):
    from services.subject_detection_service import detect_objects
    from services.subject_context_service import subject_context
    try:
        with Image.open(path) as image:
            small=image.convert('RGB');small.thumbnail((640,640))
            objects=detect_objects(small)
            if objects:return subject_context(small,objects[0])
    except Exception:pass
    return {'portrait_type':'unknown','face_bbox':None,'anchor_kind':'unknown'}

def context_for(candidate):
    existing=candidate.params.get('subject_context')
    if existing:return existing
    path=Path(candidate.image_path)
    return candidate_context(str(path),path.stat().st_mtime_ns)

def vector(features,context,task):
    features=np.asarray(features,dtype=float)
    # Fixed units: no candidate-dependent or per-user standardization.
    from services.creator_style_service import feature_scale
    z=np.clip(features/feature_scale(task),-10,10)
    kind=context.get('portrait_type','unknown')
    one=np.array([kind==k for k in KINDS],float)
    # Shared nonlinear utility + shrunk contextual deviations.
    return np.concatenate([z,z*z,*[z*value for value in one]])

def fit_residual(feature_a,feature_b,contexts_a,contexts_b,labels,base_margin,task):
    a=np.array([vector(f,c,task) for f,c in zip(feature_a,contexts_a)])
    b=np.array([vector(f,c,task) for f,c in zip(feature_b,contexts_b)])
    x=a-b;y=np.asarray(labels,float);offset=np.asarray(base_margin,float)
    penalty=np.ones(x.shape[1])*8
    penalty[24:]=24 # sparse contexts shrink toward shared preference
    def objective(w):
        logits=offset+x@w
        loss=np.logaddexp(0,logits).sum()-y@logits+.5*np.sum(penalty*w*w)
        return loss,x.T@(expit(logits)-y)+penalty*w
    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not result.success or not np.isfinite(result.x).all():raise ValueError('Context fitting did not converge')
    return {'schema':SCHEMA,'task':task,'weights':result.x.tolist(),'pair_count':len(y),
            'context_counts':{k:sum(c.get('portrait_type')==k for c in contexts_a) for k in KINDS},
            'readiness':'initial' if len(y)<20 else 'developing','validated':False}

def residual_scores(payload,features,contexts):
    if payload.get('schema')!=SCHEMA:raise ValueError('Unsupported context schema')
    weights=np.asarray(payload['weights'])
    return np.array([vector(f,c,payload['task'])@weights for f,c in zip(features,contexts)])


def contextual_features(candidate):
    from adapters.part_b_adapter import _features,composition_features
    if candidate.task!='composition' or candidate.params.get('subject_context'):
        return _features(candidate)
    context=context_for(candidate)
    box=context.get('composition_bbox');size=context.get('image_size')
    if box and size:
        w,h=size
        return composition_features(candidate.image_path,[box[0]/w,box[1]/h,box[2]/w,box[3]/h])[0]
    return _features(candidate)
