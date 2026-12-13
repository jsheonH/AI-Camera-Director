"""Photo-grouped CV: legacy ranker vs context residual. Run from repo root.
No images are sent to external APIs. Existing choices only; no synthetic results
are represented as user evaluation. Outputs sample counts and paired accuracy.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ai_camera_director'))
from storage import Storage
from adapters.part_b_adapter import _features
from part_b.model_api import PreferenceRanker
from services.context_learning_service import context_for,fit_residual,residual_scores,contextual_features

def evaluate(storage,user,task,max_train=None):
    rows=[]
    for answer in storage.choices(user,task):
        if answer['winner'] is None:continue
        a,b=storage.candidate(answer['left_id']),storage.candidate(answer['right_id'])
        rows.append((a.source_image_id,_features(a),_features(b),context_for(a),context_for(b),int(answer['winner']==a.candidate_id),contextual_features(a),contextual_features(b)))
    results=[]
    for photo in sorted({r[0] for r in rows}):
        train=[r for r in rows if r[0]!=photo];test=[r for r in rows if r[0]==photo]
        if max_train is not None:
            rng=np.random.default_rng(17)
            train=[train[i] for i in rng.permutation(len(train))[:max_train]]
        if len(train)<6:continue
        a,b,ca,cb,y=map(list,zip(*[(r[1],r[2],r[3],r[4],r[5]) for r in train]))
        base=PreferenceRanker(task).fit(a,b,y)
        residual=fit_residual([r[6] for r in train],[r[7] for r in train],ca,cb,y,base.score(a)-base.score(b),task)
        for r in test:
            margin=float((base.score(r[1])-base.score(r[2]))[0])
            enhanced=margin+float(residual_scores(residual,[r[6],r[7]],[r[3],r[4]])@[1,-1])
            results.append({'photo':photo,'context':r[3].get('portrait_type','unknown'),'legacy_correct':int((margin>0)==r[5]),'context_correct':int((enhanced>0)==r[5])})
    return {'task':task,'decisive_choices':len(rows),'evaluated_pairs':len(results),'photo_groups':len({r['photo'] for r in results}),
            'legacy_accuracy':np.mean([r['legacy_correct'] for r in results]).item() if results else None,
            'context_accuracy':np.mean([r['context_correct'] for r in results]).item() if results else None,
            'by_type':{kind:{'n':len([r for r in results if r['context']==kind]),
                'legacy_accuracy':float(np.mean([r['legacy_correct'] for r in results if r['context']==kind])),
                'context_accuracy':float(np.mean([r['context_correct'] for r in results if r['context']==kind]))} for kind in sorted({r['context'] for r in results})},'rows':results}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--user',required=True);p.add_argument('--task',choices=['composition','color'],default='composition');p.add_argument('--output',required=True);p.add_argument('--learning-curve',action='store_true')
    a=p.parse_args();store=Storage(a.data);result=evaluate(store,a.user,a.task)
    if a.learning_curve:
        result['learning_curve']=[{'max_train':n,**{k:v for k,v in evaluate(store,a.user,a.task,n).items() if k not in ('rows','by_type')}} for n in (6,12,24)]
    Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
