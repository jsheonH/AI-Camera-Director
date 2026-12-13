"""Score real in-memory crop previews using the saved composition ranker."""
import time
import threading
import logging
import numpy as np
from PIL import Image
from adapters.part_b_adapter import load_part_b_model, composition_features
from adapters.part_a_adapter import TEMPLATES, candidate_rect
from services.guidance_service import build_composition_guidance


class LivePreferenceGuidance:
    def __init__(self, metadata, creator=None):
        self.creator=creator if creator and creator.get('strength',0)>0 and creator['features'].get('composition') else None
        self.model = load_part_b_model(metadata['model_path']) if metadata else None
        if self.model is not None and (self.model.kind != 'composition' or not self.model.is_personalized):
            raise ValueError('A personalized composition model is required')
        if self.model is None and self.creator is None:
            raise ValueError('A personal model or composition references are required')
        self.label='Creator style' if self.creator else 'Personal profile'
        self.updated = 0.0
        self.message = 'Personal profile: analyzing framing...'
        self._lock = threading.Lock()
        self._busy = False
        self._generation = 0
        self.target = None

    def reset(self):
        with self._lock:
            self._generation += 1
            self.updated = 0.0
            self.target = None
            self.message = 'Personal profile: analyzing framing...'

    def __call__(self, rgb, bbox):
        # Never queue frames or wait for ranking on the video callback thread.
        with self._lock:
            if self.target is not None:
                h, w = rgb.shape[:2]
                target = [self.target[0]*w,self.target[1]*h,self.target[2]*w,self.target[3]*h]
                return self.label + ': ' + build_composition_guidance(bbox,target,(w,h),(w,h)).summary
            if not self._busy and time.monotonic() - self.updated >= 1.0:
                self._busy = True
                generation = self._generation
                threading.Thread(target=self._update,
                    args=(rgb.copy(), list(bbox), generation), daemon=True).start()
            return self.message

    def _update(self, rgb, bbox, generation):
        try:
            message, target = self._score(rgb, bbox)
        except Exception:
            logging.getLogger(__name__).exception('Live preference scoring failed')
            message = 'Personal guidance unavailable; retrying...'
            target = None
        with self._lock:
            if generation == self._generation:
                self.message = message
                self.target = target
                self.updated = time.monotonic()
            self._busy = False

    def _score(self, rgb, bbox):
        image = Image.fromarray(rgb)
        width, height = image.size
        options = [(image, list(bbox))]
        for factor, pairs in TEMPLATES.items():
            for level in sorted({v for pair in pairs for v in pair}):
                rect = candidate_rect(bbox, width, height, factor, level, out_size=96)
                if rect is None:
                    continue
                x, y, w, h = rect
                x, y = max(0, round(x)), max(0, round(y))
                w, h = min(round(w), width-x), min(round(h), height-y)
                box = [bbox[0]-x, bbox[1]-y, bbox[2]-x, bbox[3]-y]
                if w > 0 and h > 0 and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h:
                    options.append((image.crop((x,y,x+w,y+h)), box))
        features = []
        for crop, box in options:
            cw, ch = crop.size
            preview = crop.copy()
            preview.thumbnail((320,320))
            features.append(composition_features(np.asarray(preview),
                [box[0]/cw,box[1]/ch,box[2]/cw,box[3]/ch])[0])
        from services.creator_style_service import reference_scores,normalized
        scores=np.asarray(self.model.score(np.asarray(features))) if self.model is not None else None
        if self.creator:
            reference=reference_scores(self.creator,'composition',features)
            alpha=self.creator['strength']
            scores=((1-alpha)*normalized(scores)+alpha*normalized(reference)
                    if scores is not None else normalized(reference))
        if not np.isfinite(scores).all():
            raise ValueError('Invalid live preference scores')
        winner = int(np.argmax(scores))
        crop, box = options[winner]
        advice = build_composition_guidance(bbox, box, image.size, crop.size)
        return self.label + ': ' + advice.summary, list(advice.target_bbox)

    def target_box(self):
        with self._lock:
            return list(self.target) if self.target is not None else None
