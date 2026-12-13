"""Label a folder of original photos for A/B pool curation, without modifying images."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ai_camera_director'))
from PIL import Image,ImageOps
from services.subject_detection_service import detect_objects
from services.subject_context_service import subject_context
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--photos',required=True);p.add_argument('--output',required=True);a=p.parse_args();rows=[]
 for path in sorted(Path(a.photos).rglob('*')):
  if path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
  try:
   with Image.open(path) as src:
    image=ImageOps.exif_transpose(src).convert('RGB');image.thumbnail((1600,1600))
   found=detect_objects(image)
   rows.append({'source':str(path),'context':subject_context(image,found[0]) if found else None,'review_required':True})
  except Exception:rows.append({'source':str(path),'error':'analysis_failed','review_required':True})
 Path(a.output).write_text(json.dumps(rows,indent=2))
 print('Labeled',len(rows),'photos. Review before adding to A/B data; split by original source.')
