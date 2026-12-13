"""Reference-feature matching, separate from A/B preference learning."""
import hashlib,json
import numpy as np
from adapters.part_b_adapter import color_features,composition_features,_features
from services.subject_detection_service import detect_objects

def profile_path(storage,user):
    return storage.root/'creator_styles'/(hashlib.sha256(user.encode()).hexdigest()+'.json')

def load_style(storage,user):
    path=profile_path(storage,user)
    return json.loads(path.read_text()) if path.exists() else None

def save_style(storage,user,images,source,strength):
    values={'color':[],'composition':[]}
    for image in images:
        values['color'].append(color_features(np.asarray(image))[0].tolist())
        objects=detect_objects(image)
        if objects:
            w,h=image.size
            box=objects[0]['bbox']
            values['composition'].append(composition_features(np.asarray(image),[box[0]/w,box[1]/h,box[2]/w,box[3]/h])[0].tolist())
    payload={'source':source,'strength':strength,'image_count':len(images),'features':values}
    path=profile_path(storage,user);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload

def style_scores(profile,task,candidates):
    return reference_scores(profile,task,[_features(c) for c in candidates])

def normalized(scores):
    scores=np.asarray(scores,dtype=float)
    return (scores-scores.min())/max(float(np.ptp(scores)),1e-9)


def reference_scores(profile,task,features):
    refs=np.asarray(profile['features'].get(task,[]),dtype=float)
    features=np.asarray(features,dtype=float)
    if not len(refs):return None
    scale=np.maximum(np.std(np.vstack([refs,features]),axis=0),1e-4)
    scores=-np.min(np.mean(((features[:,None,:]-refs[None,:,:])/scale)**2,axis=2),axis=1)
    if not np.isfinite(scores).all():raise ValueError('Invalid reference features')
    return scores
