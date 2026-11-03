"""Replace MockRankingAdapter with B's adapter without changing the UI.
Mock fitting is a mean signed feature difference, NOT a validated preference model.
"""
import hashlib
import json
import numpy as np
from PIL import Image
from schemas import CandidateScore
from storage import now

MIN_CHOICES=4  # Workflow gate only, not a statistical sufficiency claim.


def mock_features(candidate):
    with Image.open(candidate.image_path) as image:
        w,h=image.size
        if candidate.task=='composition':
            if candidate.subject_bbox is None:
                raise ValueError('Composition features require a subject box.')
            l,t,r,b=candidate.subject_bbox
            return np.array([(l+r)/(2*w),(t+b)/(2*h),(r-l)*(b-t)/(w*h),
                             t/h,l/w,(w-r)/w,(h-b)/h],dtype=float)
        arr=np.asarray(image.convert('RGB').resize((96,96)),dtype=float)/255
        gray=arr@np.array([.2126,.7152,.0722])
        means=arr.mean(axis=(0,1))
        return np.array([gray.mean(),gray.std(),*(means.tolist()),
                         (arr.max(axis=2)-arr.min(axis=2)).mean()])


class MockRankingAdapter:
    kind='mock'
    label='Mock ranker · integration only'

    def __init__(self, storage):
        self.storage=storage

    def train_model(self,user_id,task):
        choices=[c for c in self.storage.choices(user_id,task) if c['winner'] is not None]
        if len(choices)<MIN_CHOICES:
            raise ValueError(f'Choose at least {MIN_CHOICES} pairs (excluding skips) for this demo model.')
        samples=[]; diffs=[]
        for choice in choices:
            a=mock_features(self.storage.candidate(choice['left_id']))
            b=mock_features(self.storage.candidate(choice['right_id']))
            samples.extend([a,b])
            diffs.append((a-b) if choice['winner']==choice['left_id'] else (b-a))
        mean=np.mean(samples,axis=0); scale=np.maximum(np.std(samples,axis=0),.05)
        weights=np.mean(np.asarray(diffs)/scale,axis=0)
        weights/=max(np.linalg.norm(weights),1.)
        fingerprint=hashlib.sha256(json.dumps(choices,sort_keys=True).encode()).hexdigest()[:12]
        model={'kind':'mock','task':task,'version':f'mock-v1-{fingerprint}',
               'feature_schema':f'mock-{task}-v1','mean':mean.tolist(),'scale':scale.tolist(),
               'weights':weights.tolist(),'choice_count':len(choices),'trained_at':now(),
               'training_pair_ids':[c['pair_id'] for c in choices]}
        self.storage.save_model(user_id,task,model)
        return model

    def load_model(self,user_id,task):
        model=self.storage.load_model(user_id,task)
        if model and (model.get('kind')!='mock' or model.get('feature_schema')!=f'mock-{task}-v1'):
            raise ValueError('Model belongs to a different adapter or feature schema. Retrain or switch adapter.')
        return model

    def score_candidates(self,model,candidates):
        output=[]
        for candidate in candidates:
            if candidate.task!=model['task']: raise ValueError('Model task mismatch')
            f=(mock_features(candidate)-np.array(model['mean']))/np.array(model['scale'])
            score=float(f@np.array(model['weights']))
            if not np.isfinite(score): raise ValueError('Non-finite model score')
            output.append(CandidateScore(candidate.candidate_id,score,model['version']))
        return output
