# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow==13.0.0", "numpy==2.5.4"]  # numpy: imported via check_photos
# ///
"""Click-and-drag helper to mark the subject box on each photo and write boxes.csv.

The CSV (filename,x1,y1,x2,y2,facing) is what check_photos.py and make_pairs.py read.
Coordinates are full-resolution pixels of the photo after EXIF rotation, and filenames are
paths relative to the photos folder.

What to box: in portrait/ photos the HEAD (top of hair or hat to chin, ear to ear); everywhere
else the whole subject. The status bar says which.

Usage
  uv run tools/draw_boxes.py photos/
  uv run tools/draw_boxes.py photos/ --boxes boxes.csv
  uv run tools/draw_boxes.py photos/ --only portrait      just one category folder (other boxes kept)

Keys
  drag mouse         draw the subject box (a new drag replaces the old one; saved immediately)
  Enter / Space / ->   next photo          <-   previous photo
  Backspace          delete this photo's box
  l / r / n          which way the subject faces: left / right / none (optional)
  Esc / q            quit
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from PIL import Image, ImageOps

from check_photos import IMAGE_EXTS
from composition import box_kind

FIELDS = ["filename", "x1", "y1", "x2", "y2", "facing"]
FACING = {"l": "left", "r": "right", "n": "none"}
MIN_VIEW_DRAG = 6  # px; smaller drags are treated as accidental clicks


def view_to_image(pt: tuple[float, float], scale: float, W: int, H: int) -> tuple[float, float]:
    """Canvas coordinate -> full-resolution image coordinate, clamped to the image."""
    x, y = pt[0] / scale, pt[1] / scale
    return min(max(x, 0.0), float(W)), min(max(y, 0.0), float(H))


def make_box(p0, p1, scale: float, W: int, H: int) -> tuple[int, int, int, int]:
    """Two canvas corner points (any order) -> (x1, y1, x2, y2) integer image pixels."""
    ax, ay = view_to_image(p0, scale, W, H)
    bx, by = view_to_image(p1, scale, W, H)
    return (round(min(ax, bx)), round(min(ay, by)), round(max(ax, bx)), round(max(ay, by)))


def read_boxes(path: Path) -> dict[str, dict]:
    boxes: dict[str, dict] = {}
    if path.is_file():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                boxes[row["filename"].replace("\\", "/")] = {
                    "box": tuple(int(float(row[k])) for k in ("x1", "y1", "x2", "y2")),
                    "facing": (row.get("facing") or "").strip(),
                }
    return boxes


def write_boxes(path: Path, boxes: dict[str, dict]) -> None:
    """Rewrite the CSV atomically so a crash never leaves a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for name in sorted(boxes):
            x1, y1, x2, y2 = boxes[name]["box"]
            w.writerow([name, x1, y1, x2, y2, boxes[name].get("facing", "")])
    os.replace(tmp, path)


def run_gui(folder: Path, photos: list[Path], boxes_path: Path) -> None:
    import tkinter as tk
    from PIL import ImageTk

    rels = [p.relative_to(folder).as_posix() for p in photos]
    boxes = read_boxes(boxes_path)
    root = tk.Tk()
    root.title("Draw subject boxes")
    max_w, max_h = min(1200, root.winfo_screenwidth() - 100), min(780, root.winfo_screenheight() - 200)
    status = tk.Label(root, anchor="w", font=("Segoe UI", 11))
    status.pack(fill="x")
    canvas = tk.Canvas(root, width=max_w, height=max_h, bg="#222", highlightthickness=0, cursor="crosshair")
    canvas.pack()

    state = {"i": next((k for k, r in enumerate(rels) if r not in boxes), 0),
             "scale": 1.0, "W": 1, "H": 1, "tk": None, "start": None, "rect": None}

    def show_box() -> None:
        if state["rect"]:
            canvas.delete(state["rect"])
            state["rect"] = None
        entry = boxes.get(rels[state["i"]])
        if entry:
            s = state["scale"]
            x1, y1, x2, y2 = (v * s for v in entry["box"])
            state["rect"] = canvas.create_rectangle(x1, y1, x2, y2, outline="#00e0ff", width=2)
        update_status()

    def update_status(msg: str = "") -> None:
        i = state["i"]
        entry = boxes.get(rels[i])
        done = sum(1 for r in rels if r in boxes)
        info = f"box {entry['box']}  facing: {entry['facing'] or '-'}" if entry else "no box yet (drag to draw)"
        what = ("BOX THE HEAD (hair/hat to chin)" if box_kind(rels[i].split("/")[0]) == "head"
                else "BOX THE WHOLE SUBJECT")
        status.config(text=f" {i + 1}/{len(rels)}  {what}  |  {rels[i]}  |  {info}  |  {done}/{len(rels)} done  {msg}")

    def load() -> None:
        img = ImageOps.exif_transpose(Image.open(photos[state["i"]])).convert("RGB")
        state["W"], state["H"] = img.size
        state["scale"] = min(max_w / img.width, max_h / img.height, 1.0)
        view = img.resize((round(img.width * state["scale"]), round(img.height * state["scale"])),
                          Image.Resampling.LANCZOS)
        state["tk"] = ImageTk.PhotoImage(view)
        canvas.delete("all")
        canvas.config(width=view.width, height=view.height)
        canvas.create_image(0, 0, anchor="nw", image=state["tk"])
        state["rect"] = None
        show_box()

    def go(delta: int) -> None:
        state["i"] = min(max(state["i"] + delta, 0), len(rels) - 1)
        load()

    def on_press(e) -> None:
        state["start"] = (e.x, e.y)

    def on_drag(e) -> None:
        if state["start"] is None:
            return
        if state["rect"]:
            canvas.delete(state["rect"])
        x0, y0 = state["start"]
        state["rect"] = canvas.create_rectangle(x0, y0, e.x, e.y, outline="#ffd400", width=2)

    def on_release(e) -> None:
        x0, y0 = state["start"] or (e.x, e.y)
        state["start"] = None
        if abs(e.x - x0) < MIN_VIEW_DRAG or abs(e.y - y0) < MIN_VIEW_DRAG:
            show_box()
            return
        box = make_box((x0, y0), (e.x, e.y), state["scale"], state["W"], state["H"])
        old = boxes.get(rels[state["i"]], {})
        boxes[rels[state["i"]]] = {"box": box, "facing": old.get("facing", "")}
        write_boxes(boxes_path, boxes)
        show_box()

    def on_key(e) -> None:
        k = e.keysym.lower()
        rel = rels[state["i"]]
        if k in ("return", "space", "right"):
            go(1)
        elif k == "left":
            go(-1)
        elif k == "backspace":
            if boxes.pop(rel, None):
                write_boxes(boxes_path, boxes)
            show_box()
        elif k in FACING:
            if rel in boxes:
                boxes[rel]["facing"] = FACING[k]
                write_boxes(boxes_path, boxes)
                update_status()
            else:
                update_status("(draw a box first)")
        elif k in ("escape", "q"):
            root.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Key>", on_key)
    load()
    root.mainloop()
    print(f"Saved {len(boxes)} box(es) to {boxes_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="photos folder (subfolders are scanned)")
    ap.add_argument("--boxes", type=Path, default=Path("boxes.csv"), help="CSV to read/write (default boxes.csv)")
    ap.add_argument("--only", help="only show photos in this category subfolder, e.g. portrait")
    args = ap.parse_args()
    if not args.folder.is_dir():
        sys.exit(f"not a folder: {args.folder}")
    photos = sorted(p for p in args.folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.only:
        photos = [p for p in photos if p.relative_to(args.folder).parts[0] == args.only]
    if not photos:
        sys.exit(f"no images found in {args.folder}" + (f"/{args.only}" if args.only else ""))
    try:
        import tkinter  # noqa: F401
    except ImportError:
        sys.exit("tkinter is not available in this Python. Try: uv run --python 3.12 tools/draw_boxes.py ...")
    run_gui(args.folder, photos, args.boxes)


if __name__ == "__main__":
    main()
