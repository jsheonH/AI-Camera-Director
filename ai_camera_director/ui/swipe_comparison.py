"""Touch-native A/B carousel; swiping previews never records a preference."""
import base64
import mimetypes
from pathlib import Path
import streamlit.components.v1 as components


def render_swipe_comparison(left_path,right_path):
    slides=[]
    for label,path in zip(('A','B'),(left_path,right_path)):
        path=Path(path)
        mime=mimetypes.guess_type(str(path))[0] or 'image/jpeg'
        data=base64.b64encode(path.read_bytes()).decode('ascii')
        slides.append(f'<section aria-label="Option {label}"><span>Option {label}</span><img draggable="false" alt="Option {label}" src="data:{mime};base64,{data}"></section>')
    components.html("""<!doctype html><html lang="en"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font:16px system-ui,sans-serif;color:#f4f8fb;background:transparent}
.viewport{max-width:760px;margin:auto}.track{display:flex;width:100%;overflow-x:auto;scroll-snap-type:x mandatory;border-radius:12px;scrollbar-width:none;overscroll-behavior-x:contain;background:#121722}.track::-webkit-scrollbar{display:none}
section{position:relative;flex:0 0 100%;scroll-snap-align:start;scroll-snap-stop:always;height:340px;min-width:0}img{width:100%;height:100%;object-fit:contain;user-select:none}section span{position:absolute;top:10px;left:10px;background:#111c;color:#fff;padding:6px 10px;border-radius:8px;font-weight:600}
.controls{display:flex;align-items:center;justify-content:center;gap:18px;margin-top:8px}button{min-width:44px;min-height:44px;background:#1d2935;color:#fff;border:1px solid #718296;border-radius:8px;cursor:pointer;font-size:20px}button:focus-visible,.track:focus-visible{outline:3px solid #50e4c6;outline-offset:2px}button:disabled{opacity:.4;cursor:default}#position{font-size:14px;min-width:76px;text-align:center}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
</style><div class="viewport"><div class="track" tabindex="0" role="region" aria-label="Swipe between photo A and B">"""+''.join(slides)+"""</div>
<div class="controls"><button id="prev" aria-label="Show option A">‹</button><span id="position" aria-live="polite">A · 1 of 2</span><button id="next" aria-label="Show option B">›</button></div></div>
<script>
const track=document.querySelector('.track'),prev=document.querySelector('#prev'),next=document.querySelector('#next'),position=document.querySelector('#position');let index=0;
function update(){index=Math.round(track.scrollLeft/track.clientWidth);position.textContent=(index?'B':'A')+' · '+(index+1)+' of 2';prev.disabled=index===0;next.disabled=index===1}
function go(i){track.scrollTo({left:i*track.clientWidth,behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'})}
prev.onclick=()=>go(0);next.onclick=()=>go(1);track.addEventListener('scroll',update,{passive:true});track.onkeydown=e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();go(e.key==='ArrowRight'?1:0)}};
new ResizeObserver(()=>{track.scrollLeft=index*track.clientWidth}).observe(track);update();
</script></html>""",height=405,scrolling=False)
