"""Stable randomized presentation: refresh does not change left/right assignment."""
import hashlib
import random


def ordered_pair(user,pair):
    ids=[pair.candidate_a,pair.candidate_b]
    if int(hashlib.sha256(f'{user}:{pair.pair_id}'.encode()).hexdigest(),16)%2:
        ids.reverse()
    return ids


def pending_pairs(storage,user,task):
    answered={c['pair_id'] for c in storage.choices(user,task)}
    pairs=[p for p in storage.pairs(task,'train') if p.pair_id not in answered]
    random.Random(f'{user}:{task}:queue-v1').shuffle(pairs)
    return pairs


def evaluation_order(user,result_id,task):
    methods=['baseline','personalized']
    if int(hashlib.sha256(f'{user}:{result_id}:{task}'.encode()).hexdigest(),16)%2:
        methods.reverse()
    return methods
