"""Synthetic illustrations for plumbing tests only; not research/evaluation evidence."""
from pathlib import Path
import itertools
from PIL import Image, ImageDraw
from schemas import Pair
from candidates.images import image_id
from candidates.crops import generate_crop_candidates
from candidates.colors import generate_color_candidates


def scene(index=0):
    w,h=960,720
    palettes=[('#bbd1d4','#5b8585','#edb78a'),('#d7c8b1','#8d9b80','#bd7d5c'),
              ('#b8c7d9','#6b8e96','#e9aa83'),('#e2cbb5','#729288','#ba785c')]
    sky,hill,shirt=palettes[index%4]
    im=Image.new('RGB',(w,h),sky); d=ImageDraw.Draw(im)
    d.ellipse((700,75,800,175),fill='#f5e4bb')
    d.polygon([(0,420),(200,270),(430,440),(700,250),(960,400),(960,720),(0,720)],fill=hill)
    d.rectangle((0,540,960,720),fill='#ded6bd')
    for k in range(6):
        x=25+k*165; d.line((x,570,x+110,700),fill='#c5bea5',width=5)
    x=[390,515,290,440][index%4]; y=270
    d.ellipse((x+15,y,x+95,y+80),fill='#dfb18e')
    d.rounded_rectangle((x,y+76,x+110,y+240),radius=25,fill=shirt)
    d.rectangle((x+12,y+230,x+44,y+325),fill='#324747')
    d.rectangle((x+68,y+230,x+100,y+325),fill='#324747')
    return im,[x,y,x+110,y+325]


def seed_demo(storage):
    if storage.pairs(): return
    for i in range(3):
        im,box=scene(i); sid=image_id(im); output=storage.root/'demo'/sid
        crops=generate_crop_candidates(im,sid,box,output)
        colors=generate_color_candidates(im,sid,output)
        for task,pool in [('composition',crops),('color',colors)]:
            for c in pool: storage.put_candidate(c)
            # Four controlled pairs per scene and task: 12 in each queue.
            choices=list(itertools.combinations(pool,2))
            for n in range(4):
                a,b=choices[round(n*(len(choices)-1)/3)]
                storage.put_pair(Pair(f'demo-{task}-{i}-{n}',task,a.candidate_id,b.candidate_id))
