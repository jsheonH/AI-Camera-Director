"""Reference-feature matching, separate from A/B preference learning."""
import hashlib,json
import numpy as np
from adapters.part_b_adapter import color_features,composition_features,_features
from services.subject_detection_service import detect_objects

def profile_path(storage,user):
    return storage.root/'creator_styles'/(hashlib.sha256(user.encode()).hexdigest()+'.json')

def load_style(storage,user):
    path=profile_path(storage,user)
    if not path.exists():return None
    profile=json.loads(path.read_text())
    if profile.get('feature_schema')!='reference-fixed-v2':
        profile['needs_rebuild']=True
        profile['features']=dict(profile['features'],composition=[])
    return profile

def save_style(storage,user,images,source,strength):
    values={'color':[],'composition':[]}
    contexts=[]
    from services.subject_context_service import subject_context
    for image in images:
        values['color'].append(color_features(np.asarray(image))[0].tolist())
        objects=detect_objects(image)
        if objects:
            w,h=image.size
            context=subject_context(image,objects[0])
            contexts.append(context)
            box=context['composition_bbox']
            values['composition'].append(composition_features(np.asarray(image),[box[0]/w,box[1]/h,box[2]/w,box[3]/h])[0].tolist())
    payload={'feature_schema':'reference-fixed-v2','context_schema':'subject-context-v1','reference_contexts':contexts,'source':source,'strength':strength,'image_count':len(images),'features':values}
    path=profile_path(storage,user);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload

def style_scores(profile,task,candidates,context=None):
    return reference_scores(profile,task,[_features(c) for c in candidates],context)

def feature_scale(task):
    return np.array([.25,.25,.2,.25,.25,.25,.25,1,1,.15,.15,.3] if task=='composition'
                    else [25,20,20,15,20,15,30,.1,.1,25,25,15],float)

def normalized(scores):
    # Bounded utility without stretching negligible differences to full range.
    return np.tanh(np.asarray(scores,dtype=float)/2)

def reference_scores(profile,task,features,context=None):
    refs=np.asarray(profile['features'].get(task,[]),dtype=float)
    features=np.asarray(features,dtype=float)
    if not len(refs):return None
    contexts=profile.get('reference_contexts',[])
    if task=='composition' and context and len(contexts)==len(refs):
        kind=context.get('portrait_type','unknown')
        matched=[i for i,c in enumerate(contexts) if c.get('portrait_type')==kind]
        if matched:refs=refs[matched]
    distance=np.mean(((features[:,None,:]-refs[None,:,:])/feature_scale(task))**2,axis=2)
    # Average several nearby references to reduce single-image outlier effects.
    k=min(3,len(refs));scores=-np.mean(np.sort(distance,axis=1)[:,:k],axis=1)
    if not np.isfinite(scores).all():raise ValueError('Invalid reference features')
    return scores

def reference_weight(profile,task):
    n=len(profile['features'].get(task,[]))
    return float(profile['strength'])*min(1.,n/6)
