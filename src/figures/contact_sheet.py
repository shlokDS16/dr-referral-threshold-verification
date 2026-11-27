"""contact_sheet.py: one image with every figure, labelled, for the owner and for your own overview.
Usage: python contact_sheet.py <figures_dir> <out.png> [columns=4] [thumb_px=520]   (needs Pillow; do not use python -I)
Takes every *.png in the folder (not *_prev.png, not names starting with '_'), sorted by name, draws the file name under each
thumbnail. It is an overview only: it never replaces viewing each figure at full size."""
import glob, os, sys
from PIL import Image, ImageDraw
src, out = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 4
th = int(sys.argv[4]) if len(sys.argv) > 4 else 520
files = [f for f in sorted(glob.glob(os.path.join(src, "*.png"))) if not os.path.basename(f).startswith("_") and not f.endswith("_prev.png")]
if not files:
    raise SystemExit("no PNG files in " + src)
cell_h = int(th * 0.8) + 26
rows = (len(files) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (th + 10) + 10, rows * (cell_h + 10) + 10), "white")
d = ImageDraw.Draw(sheet)
for i, f in enumerate(files):
    im = Image.open(f).convert("RGB")
    im.thumbnail((th, int(th * 0.8)))
    x = 10 + (i % cols) * (th + 10); y = 10 + (i // cols) * (cell_h + 10)
    sheet.paste(im, (x, y)); d.text((x, y + int(th * 0.8) + 6), os.path.basename(f)[:60], fill="black")
sheet.save(out)
print(f"{len(files)} figure(s) -> {out}")
