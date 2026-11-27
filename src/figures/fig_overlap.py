"""fig_overlap.py: bounding-box overlap check for matplotlib figures. Import and call before savefig:
    from fig_overlap import check_overlaps
    problems = check_overlaps(fig)       # list of strings; empty = no overlap found
Checks every visible Text artist (titles, labels, tick labels, annotations, legend texts) against every other, and against the
figure edge. Tick labels of one axis that touch each other are reported. Run after tight_layout / constrained layout and with
the final figure size. Text over a legend frame or over data marks still needs your eyes (view the PNG)."""
import itertools
def _boxes(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    out = []
    skip = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    skip.update([id(tick.label1), id(tick.label2)])
    for t in fig.findobj(match=lambda a: hasattr(a, "get_text") and hasattr(a, "get_window_extent")):
        try:
            if id(t) in skip or not t.get_visible() or not str(t.get_text()).strip():
                continue
            bb = t.get_window_extent(r)
            if bb.width > 0 and bb.height > 0:
                out.append((str(t.get_text())[:30], bb))
        except Exception:
            pass
    return out, r
def check_overlaps(fig, pad=0.5):
    boxes, r = _boxes(fig)
    W, H = fig.canvas.get_width_height()
    probs = []
    for (a, ba), (b, bb) in itertools.combinations(boxes, 2):
        if ba.x0 < bb.x1 - pad and bb.x0 < ba.x1 - pad and ba.y0 < bb.y1 - pad and bb.y0 < ba.y1 - pad:
            probs.append(f"overlap: '{a}' x '{b}'")
    for a, ba in boxes:
        if ba.x0 < -1 or ba.y0 < -1 or ba.x1 > W + 1 or ba.y1 > H + 1:
            probs.append(f"clipped by figure edge: '{a}'")
    return probs
