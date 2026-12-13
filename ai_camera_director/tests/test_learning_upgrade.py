import numpy as np
import pytest
from PIL import Image
from services.context_learning_service import fit_residual,residual_scores
from services.creator_style_service import reference_scores,normalized
from services.ai_assist_service import analyze,SCHEMA


def test_nonlinear_and_context_training():
    rng=np.random.default_rng(17)
    a=rng.random((80,12));b=rng.random((80,12))
    context=[{'portrait_type':'half_body'}]*80
    labels=(abs(a[:,0]-.5)<abs(b[:,0]-.5)).astype(int)
    fit=fit_residual(a,b,context,context,labels,np.zeros(80),'composition')
    scores=residual_scores(fit,[[.1]*12,[.5]*12,[.9]*12],[context[0]]*3)
    assert np.isfinite(scores).all()
    assert fit['context_counts']['half_body']==80
    assert fit['validated'] is False


def test_reference_scores_independent_of_other_candidates():
    profile={'features':{'color':[[20.]*12,[30.]*12,[40.]*12]}}
    single=reference_scores(profile,'color',[[25.]*12])[0]
    batch=reference_scores(profile,'color',[[25.]*12,[10000.]*12])[0]
    assert single==pytest.approx(batch)
    assert abs(normalized([0,.0001])[1]-normalized([0,.0001])[0])<.001


def test_reference_type_matching():
    p={'features':{'composition':[[0.]*12,[1.]*12]},
       'reference_contexts':[{'portrait_type':'half_body'},{'portrait_type':'full_body'}]}
    scores=reference_scores(p,'composition',[[0.]*12,[1.]*12],{'portrait_type':'half_body'})
    assert scores[0]>scores[1]


def test_ai_cache_and_limit():
    import json
    calls=[]
    info={k:'unknown' if 'enum' in v else 'Example' for k,v in SCHEMA['properties'].items()}
    class Response:
        status_code=200
        def json(self):return {'status':'completed','output':[{'content':[{'type':'output_text','text':json.dumps(info)}]}], 'usage':{'input_tokens':100,'output_tokens':30}}
    def transport(*args,**kwargs):
        calls.append(kwargs)
        assert kwargs['json']['store'] is False
        return Response()
    state={};im=Image.new('RGB',(100,100))
    analyze(im,{},'fake','test-model',state,transport)
    cached=analyze(im,{},'fake','test-model',state,transport)
    assert cached['cached'] and len(calls)==1
    for i in range(4):analyze(im,{'i':i},'fake','test-model',state,transport)
    with pytest.raises(ValueError,match='five'):analyze(im,{'i':99},'fake','test-model',state,transport)


def test_ai_failure_does_not_cache():
    class Response:status_code=401
    state={}
    with pytest.raises(ValueError,match='401'):analyze(Image.new('RGB',(30,30)),{},'fake','test-model',state,lambda *a,**k:Response())
    assert not state['cache']
