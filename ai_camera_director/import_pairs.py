"""Import A's manifest into a fresh database. python import_pairs.py manifest.json --data-dir data_real"""
import argparse
from pathlib import Path
import json
from PIL import Image
from schemas import Candidate,Pair
from storage import Storage
from candidates.crops import validate_box


def import_manifest(path,root):
    path=Path(path).resolve(); doc=json.loads(path.read_text())
    if doc.get('schema_version')!=1: raise ValueError('Expected schema_version 1')
    candidates=[]; seen=set()
    for data in doc['candidates']:
        candidate=Candidate(**data)
        if candidate.candidate_id in seen: raise ValueError('Duplicate candidate ID')
        seen.add(candidate.candidate_id)
        image_path=(path.parent/candidate.image_path).resolve()
        with Image.open(image_path) as image:
            if image.mode!='RGB': raise ValueError('Candidates must be orientation-corrected RGB images')
            if candidate.task=='composition': validate_box(image,candidate.subject_bbox or [])
            elif candidate.task!='color': raise ValueError('Unknown task')
        candidate.image_path=str(image_path)
        candidates.append(candidate)
    by_id={c.candidate_id:c for c in candidates}; pairs=[]; seen_pairs=set(); partitions={}
    for data in doc['pairs']:
        pair=Pair(**data)
        if pair.pair_id in seen_pairs: raise ValueError('Duplicate pair ID')
        seen_pairs.add(pair.pair_id)
        a,b=by_id[pair.candidate_a],by_id[pair.candidate_b]
        if a.source_image_id!=b.source_image_id or a.task!=b.task or a.task!=pair.task:
            raise ValueError('Each pair must have the same source and task')
        if pair.candidate_a==pair.candidate_b or pair.split not in ('train','heldout'):
            raise ValueError('Invalid pair')
        previous=partitions.setdefault(a.source_image_id,pair.split)
        if previous!=pair.split: raise ValueError('Source image crosses train/heldout split')
        if pair.task=='color':
            with Image.open(a.image_path) as ia, Image.open(b.image_path) as ib:
                if ia.size!=ib.size: raise ValueError('Color pair must have identical dimensions and framing')
        pairs.append(pair)
    storage=Storage(root)
    if storage.pairs(): raise ValueError('Use a fresh data directory to avoid mixing datasets or relabeling pairs.')
    # All validation finishes before writing the candidate/pair dataset.
    with storage.connect() as connection:
        from dataclasses import asdict
        for c in candidates:
            connection.execute('INSERT INTO candidates VALUES (?,?)',(c.candidate_id,json.dumps(asdict(c))))
        for p in pairs:
            connection.execute('INSERT INTO pairs VALUES (?,?,?,?)',(p.pair_id,p.task,p.split,json.dumps(asdict(p))))
    return len(pairs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest'); parser.add_argument('--data-dir',default='data_real')
    args=parser.parse_args()
    print(f'Imported {import_manifest(args.manifest,args.data_dir)} pairs.')
