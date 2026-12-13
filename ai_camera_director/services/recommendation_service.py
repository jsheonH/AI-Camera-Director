from dataclasses import asdict
from pathlib import Path
import time
import uuid
from PIL import Image
from candidates.images import image_id, save_image
from schemas import ResultBundle
from adapters import get_ranking_adapter, get_baseline_adapter, get_candidate_adapter
from services.guidance_service import build_composition_guidance


def run_personalization(storage,user,image,bbox,ranker=None,baseline=None,candidate_adapter=None,protection_bbox=None,keep_whole_subject=False,subject_context=None):
    start=time.perf_counter(); sid=image_id(image)
    rid=uuid.uuid4().hex
    output=storage.root/'results'/rid
    original=save_image(image,output/'original.png')
    ranker=ranker or get_ranking_adapter(storage)
    baseline=baseline or get_baseline_adapter()
    candidate_adapter=candidate_adapter or get_candidate_adapter()
    crops=candidate_adapter.composition(image,sid,bbox,output/'composition')
    protection_bbox=protection_bbox or bbox
    if keep_whole_subject:
        def preserves_subject(candidate):
            rect=candidate.params.get('crop_xywh')
            if rect is None:
                with Image.open(candidate.image_path) as im:
                    return im.size==image.size
            x,y,w,h=rect
            l,t,r,b=protection_bbox
            return x<=l and y<=t and x+w>=r and y+h>=b
        crops=[c for c in crops if preserves_subject(c)]
    if subject_context:
        for candidate in crops:
            candidate.params['subject_context']=subject_context
    colors=candidate_adapter.color(image,sid,output/'color')
    candidates={'composition':crops,'color':colors}
    baselines={'composition':baseline.composition_baseline(image,sid,bbox,output/'composition'),
               'color':baseline.color_baseline(image,sid,output/'color')}
    if keep_whole_subject and not preserves_subject(baselines['composition']):
        from schemas import Candidate
        baselines['composition']=Candidate('safe-original',sid,'composition',original,
            {'crop_xywh':[0,0,*image.size]},list(bbox))
    tasks={}
    for task,pool in candidates.items():
        fallback=False; reason=None; model=None; scores=[]; winner=baselines[task]
        try:
            model=ranker.load_model(user,task)
            if not model:
                fallback=True; reason='No saved model. Baseline shown until preferences are fitted.'
            elif model.get('is_personalized') is False:
                fallback=True
                reason=(f"Part B needs {model.get('min_pairs', 6)} decisive choices; "
                        f"the generic baseline remains active.")
            elif len(pool)<2:
                fallback=True
                reason=('Only one feasible crop; keep the original framing.' if task=='composition'
                        else 'Only one feasible color grade; use the standard color recommendation.')
            else:
                scores=ranker.score_candidates(model,pool)
                by_id={c.candidate_id:c for c in pool}
                if {s.candidate_id for s in scores}!=set(by_id) or len(scores)!=len(pool):
                    raise ValueError('Adapter must return exactly one score per candidate.')
                import math
                if not all(math.isfinite(s.score) for s in scores):
                    raise ValueError('Adapter returned invalid scores.')
                ai_scene=(subject_context or {}).get('ai_scene',{})
                gaze=ai_scene.get('gaze_direction')
                def utility(score):
                    candidate=by_id[score.candidate_id]
                    if gaze not in ('left','right') or task!='composition' or not candidate.subject_bbox:return score.score
                    with Image.open(candidate.image_path) as crop:
                        center=(candidate.subject_bbox[0]+candidate.subject_bbox[2])/(2*crop.width)
                    # Small optional look-room preference; hard crop safety remains upstream.
                    return score.score+.1*((1-center) if gaze=='right' else center)
                winner=by_id[max(scores,key=utility).candidate_id]
        except Exception as error:
            fallback=True; reason=f'Model unavailable ({type(error).__name__}): {error}'
        from services.creator_style_service import load_style,style_scores,normalized,reference_weight
        creator=load_style(storage,user)
        creator_applied=False
        if creator and creator['strength']>0 and len(pool)>=2:
            reference=style_scores(creator,task,pool,subject_context)
            if reference is not None:
                import numpy as np
                alpha=reference_weight(creator,task)
                if scores:
                    mapping={score.candidate_id:score.score for score in scores}
                    personal=normalized([mapping[c.candidate_id] for c in pool])
                    combined=(1-alpha)*personal+alpha*normalized(reference)
                else:
                    combined=normalized(reference)
                winner=pool[int(np.argmax(combined))]
                fallback=False;reason=None;creator_applied=True
        guidance=None
        if task=='composition' and winner.subject_bbox is not None:
            with Image.open(winner.image_path) as target_image:
                target_size=target_image.size
            guidance=asdict(build_composition_guidance(
                bbox,winner.subject_bbox,image.size,target_size
            ))
        tasks[task]={'baseline':asdict(baselines[task]),'personalized':asdict(winner),
                     'creator_style_applied':creator_applied,
                     'recommendation_source':'creator_reference' if creator_applied else ('standard' if fallback else 'personal'),
                     'candidate_count':len(pool),'fallback':fallback,'fallback_reason':reason,
                     'model_version':model.get('version') if model else None,
                     'model_kind':model.get('kind') if model else None,
                     'baseline_label':baseline.label,
                     'candidate_label':candidate_adapter.label,
                     'scores':[asdict(s) for s in scores],
                     'guidance':guidance,
                     'source_subject_bbox':[float(value) for value in (protection_bbox if task=='color' else bbox)],
                     'protection_bbox':list(protection_bbox),
                     'subject_context':subject_context,
                     'keep_whole_subject':keep_whole_subject}
    result=ResultBundle(rid,user,sid,original,tasks,round((time.perf_counter()-start)*1000,1))
    storage.save_result(result)
    return result
