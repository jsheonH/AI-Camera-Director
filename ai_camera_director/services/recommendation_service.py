from dataclasses import asdict
from pathlib import Path
import time
import uuid
from candidates.images import image_id, save_image
from schemas import ResultBundle
from adapters import get_ranking_adapter, get_baseline_adapter, get_candidate_adapter


def run_personalization(storage,user,image,bbox,ranker=None,baseline=None,candidate_adapter=None):
    start=time.perf_counter(); sid=image_id(image)
    rid=uuid.uuid4().hex
    output=storage.root/'results'/rid
    original=save_image(image,output/'original.png')
    ranker=ranker or get_ranking_adapter(storage)
    baseline=baseline or get_baseline_adapter()
    candidate_adapter=candidate_adapter or get_candidate_adapter()
    crops=candidate_adapter.composition(image,sid,bbox,output/'composition')
    colors=candidate_adapter.color(image,sid,output/'color')
    candidates={'composition':crops,'color':colors}
    baselines={'composition':baseline.composition_baseline(image,sid,bbox,output/'composition'),
               'color':baseline.color_baseline(image,sid,output/'color')}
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
                fallback=True; reason='Only one feasible candidate; keep the original framing.'
            else:
                scores=ranker.score_candidates(model,pool)
                by_id={c.candidate_id:c for c in pool}
                if {s.candidate_id for s in scores}!=set(by_id) or len(scores)!=len(pool):
                    raise ValueError('Adapter must return exactly one score per candidate.')
                import math
                if not all(math.isfinite(s.score) for s in scores):
                    raise ValueError('Adapter returned invalid scores.')
                winner=by_id[max(scores,key=lambda s:s.score).candidate_id]
        except Exception as error:
            fallback=True; reason=f'Model unavailable ({type(error).__name__}): {error}'
        tasks[task]={'baseline':asdict(baselines[task]),'personalized':asdict(winner),
                     'candidate_count':len(pool),'fallback':fallback,'fallback_reason':reason,
                     'model_version':model.get('version') if model else None,
                     'model_kind':model.get('kind') if model else None,
                     'baseline_label':baseline.label,
                     'candidate_label':candidate_adapter.label,
                     'scores':[asdict(s) for s in scores]}
    result=ResultBundle(rid,user,sid,original,tasks,round((time.perf_counter()-start)*1000,1))
    storage.save_result(result)
    return result
