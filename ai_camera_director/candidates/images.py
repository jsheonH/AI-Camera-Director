from pathlib import Path
from io import BytesIO
import hashlib
from PIL import Image, ImageOps

MAX_BYTES = 20 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 25_000_000

def load_upload(raw):
    if len(raw)>MAX_BYTES:
        raise ValueError('Image must be smaller than 20 MB.')
    try:
        with Image.open(BytesIO(raw)) as img:
            if img.format not in ('JPEG','PNG','WEBP'):
                raise ValueError('Please use JPEG, PNG or WebP.')
            img=ImageOps.exif_transpose(img)
            # Transparent areas are composited on white, not converted to black.
            if img.mode in ('RGBA','LA') or 'transparency' in img.info:
                rgba=img.convert('RGBA'); bg=Image.new('RGBA',rgba.size,'white'); bg.alpha_composite(rgba)
                img=bg.convert('RGB')
            else: img=img.convert('RGB')
            img.thumbnail((1600,1600))
            if min(img.size)<128:
                raise ValueError('Please use an image at least 128 pixels wide and high.')
            return img.copy()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ValueError('Image resolution is too large.') from None
    except (OSError, SyntaxError):
        raise ValueError('This file is not a readable image.') from None

def image_id(image):
    return hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()[:24]

def save_image(image,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    image.save(path,'PNG')
    return str(path.resolve())
