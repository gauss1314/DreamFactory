"""Hand props of The Red Scarf: the otter's tin hurricane lantern and the little silver fish.  Owned by the otter lane.

Every shot draws these from here (in a paw the holder draws them, set down the shot does).  Each prop is a cel:
flat fills, one hard shadow, a warm dark pencil line; the drawing is decided by the frame only (seeded boil).

  fn, pts = lantern_fn(base, h, tilt=0, lit=1, f=0, light=None)     # standing on its foot at `base`
  fn, pts = lantern_hung(grip, h, swing=0, lit=1, f=0, light=None)  # hanging from its bail at `grip` (a paw)
  pts = lantern(img, base, h, ...)                                  # the same, composited into img (float RGB)
  fn, pts = fish_fn(head, tail, width, bend=0, light=None)          # a small silver fish from head to tail
  pts = fish(img, head, tail, width, ...)

`fn(cel)` draws into an lp.ink.Cel (for the otter's cel stack: otter.draw(..., extra=[(z, fn)])).
pts (screen px): lantern -> base, top, bail, flame, glass, glow_r; fish -> head, tail, mouth, mid.
Sizes: LANTERN_REL is the lantern's body height as a fraction of the otter's standing height (bail not counted);
FISH_REL the fish's length likewise (12 cm against a 40 cm otter).
"""
import math
import numpy as np
import cv2
from lp.ink import Cel, spl
from lp.paint import rgb, mix

f32 = np.float32
LANTERN_REL = .30          # body (foot to vent cap) / otter standing height: a 12 cm lantern for a 40 cm otter
BAIL_REL = .34             # the wire bail above the cap, in body heights
FISH_REL = .30             # nose to tail fork / otter standing height
FLAME = '#ffc46b'          # the colour script's lamp colour
LINE = '#2a1c22'

TIN, TIN_SH, TIN_DK = '#6c6884', '#3e3a5c', '#2a2640'
GLASS_LIT, GLASS_CORE = '#ffc46b', '#ffe6a8'


def _light(light):
    L = light or dict(dir=(.6, -.8), color='#ffc46b', amt=.8)
    d = np.asarray(L['dir'], float); d = d / (np.hypot(*d) + 1e-9)
    c = rgb(L['color']) if isinstance(L['color'], str) else np.asarray(L['color'], f32)
    return d, c, float(L.get('amt', .8))


def _boil(r, P, amp):
    return np.asarray(P, float) + r.normal(0, amp, np.shape(P))


# ------------------------------------------------------------------ the lantern
def lantern_fn(base, h, tilt=0.0, lit=1.0, f=0, seed=0, light=None, amb='#2c2a48', bail=None, lw=None, snow=0.0):
    """a small tin hurricane lantern standing on its foot.  base: bottom centre (screen px); h: body height px;
    tilt (rad, + leans the top to screen right) about the base; lit 0..1 the flame; bail: angle of the wire handle
    from straight up (None: folded down to the left, as it lies when set down); snow 0..1: a cap of snow on the top.
    The flame flickers on twos from f.  -> (fn(cel), pts)"""
    base = np.asarray(base, float)
    R = np.array([math.cos(tilt), math.sin(tilt)])
    U = np.array([math.sin(tilt), -math.cos(tilt)])
    d = f - f % 2
    rr = np.random.default_rng(9100 + seed * 31 + d // 2)
    boil = .35

    def T(P):
        P = np.asarray(P, float)
        return base + P[..., :1] * h * R + P[..., 1:2] * h * U

    def B(P):
        return _boil(rr, T(P), boil)

    Ld, Lc, La = _light(light)
    ambc = rgb(amb) if isinstance(amb, str) else np.asarray(amb, f32)
    side = 1.0 if (Ld @ R) > 0 else -1.0          # which side of the tin the key light is on
    tin = mix(rgb(TIN), Lc, .28 * La)
    tin_sh = mix(rgb(TIN_SH), ambc, .25)
    tin_dk = rgb(TIN_DK)
    warm = rgb(FLAME)
    lw = lw if lw is not None else float(np.clip(1.1 + h * .012, 1.4, 3.0))
    ln = rgb(LINE)
    fl = .5 + .5 * lit
    flick = 1 + .10 * math.sin(d * 1.37 + seed) + .06 * math.sin(d * 3.1 + 1.0)
    sway = .018 * math.sin(d * .9 + seed * .7)

    # ---- shapes (local units: x across, y up from the foot; 1 = body height)
    th = np.linspace(0, math.pi, 12)
    foot = np.array([[-.31, .0], [-.32, .15], [-.24, .19], [.24, .19], [.32, .15], [.31, .0]])
    tb = np.linspace(0, math.pi, 13)
    foot_poly = np.vstack([foot, np.c_[.31 * np.cos(tb), -.045 * np.sin(tb)]])
    globe_l = np.array([[-.19, .24], [-.25, .36], [-.27, .49], [-.25, .62], [-.18, .74]])
    globe = np.vstack([globe_l, globe_l[::-1] * [-1, 1]])
    cap = np.array([[-.25, .74], [-.27, .77], [-.13, .88], [-.09, .88], [-.09, .96], [-.12, .97], [-.12, 1.0],
                    [.12, 1.0], [.12, .97], [.09, .96], [.09, .88], [.13, .88], [.27, .77], [.25, .74]])
    collar = np.array([[-.23, .185], [-.23, .25], [.23, .25], [.23, .185]])
    # flame: a teardrop on the wick, leaning a hair with the draught
    fh = (.20 * flick * fl) if lit > 0 else 0.0
    fw = .055 * (1 + .1 * (flick - 1))
    fbase = np.array([0, .36])
    flame = np.array([fbase + [-fw, .02], fbase + [-fw * .85, fh * .45], fbase + [sway, fh], fbase + [fw * .85, fh * .45], fbase + [fw, .02], fbase + [0, -.012]])
    core = np.array([fbase + [-fw * .72, .015], fbase + [-fw * .62, fh * .38], fbase + [sway * .7, fh * .82], fbase + [fw * .62, fh * .38], fbase + [fw * .72, .015]])
    # bail: up (carried) or folded to the left side (set down)
    if bail is None:
        bail = -1.9
    bl = BAIL_REL
    a0 = np.array([-.25, .80]); a1 = np.array([.25, .80])
    pivot = np.array([0, .80])
    ts = np.linspace(-1, 1, 15)
    arc = np.c_[.25 * ts, .80 + bl * (1 - ts ** 2) ** .8]
    cb, sb = math.cos(bail), math.sin(bail)
    rot = np.array([[cb, -sb * .45], [sb, cb]])           # foreshortened: the bail swings toward/away from us
    arc_r = pivot + (arc - pivot) @ rot.T
    arc_r[:, 1] = np.maximum(arc_r[:, 1], .02)
    top_bail = arc_r[np.argmax(arc_r[:, 1])]

    pts = dict(base=base.copy(), top=T([0, 1.0]), bail=T(top_bail if bail is not None else [0, .8 + bl]),
               flame=T(fbase + [0, fh * .45]), glass=T([0, .49]), glow_r=h * (.55 + .25 * lit))

    def fn(cel):
        sd = seed * 13 + d // 2
        # bail behind when folded back, in front when up
        bail_poly = B(arc_r)
        if bail < -.6 or bail > .6:
            cel.line(spl(bail_poly), lw * 1.05, ln, (.05, .05), .2, seed=sd + 1)
            cel.line(spl(bail_poly), lw * .45, tin_sh, (.1, .1), .1, seed=sd + 2, alpha=.8)
        # foot (fount)
        fp = B(foot_poly)
        cel.fill(fp, tin)
        sh = B(np.array([[side * -.05, .0], [side * -.05, .2], [side * -.5, .2], [side * -.5, -.06]]))
        cel.shade(sh, tin_sh, within=fp)
        cel.fill(B(np.c_[.30 * np.cos(np.linspace(0, 2 * math.pi, 20)), .165 + .035 * np.sin(np.linspace(0, 2 * math.pi, 20))]), mix(tin, warm, .35 * lit))
        cel.line(np.vstack([fp, fp[:1]]), lw, ln, (0, 0), .2, seed=sd + 3)
        cel.line(B(np.c_[.29 * np.cos(np.linspace(.2, math.pi - .2, 10)), .075 - .025 * np.sin(np.linspace(.2, math.pi - .2, 10))]), lw * .6, tin_dk, (.2, .2), .2, seed=sd + 4, alpha=.7)
        # globe: lit glass with the hot core round the flame; dark glass when out
        gp = B(spl(globe, closed=True, n=6))
        if lit > 0:
            cel.fill(gp, mix(mix(rgb('#5a5470'), ambc, .3), warm, .78 * lit))
            cel.fill(B(spl(np.array([[-.17, .30], [-.20, .46], [-.15, .62], [0, .68], [.15, .62], [.20, .46], [.17, .30], [0, .27]]), closed=True, n=6)),
                     mix(warm, rgb(GLASS_CORE), .6), .95 * lit)
            cel.fill(B(flame), rgb('#ff9a3c'), .95)
            cel.fill(B(core), rgb('#fff6d8'))
        else:
            cel.fill(gp, mix(rgb('#4a4866'), ambc, .4), .85)
        # a cold reflection stripe on the glass, opposite the light
        cel.shade(B(np.array([[-side * .21, .34], [-side * .23, .48], [-side * .20, .64], [-side * .15, .64], [-side * .17, .48], [-side * .16, .34]])),
                  mix(rgb('#dfe4f6'), warm, .3 * lit), within=gp, alpha=.75)
        cel.line(np.vstack([gp, gp[:1]]), lw * .8, ln, (0, 0), .2, seed=sd + 5, alpha=.9)
        # collar and the wick holder
        cp_ = B(collar)
        cel.fill(cp_, tin_sh); cel.line(np.vstack([cp_, cp_[:1]]), lw * .8, ln, (0, 0), .2, seed=sd + 6)
        # guards: three wires bowing round the globe
        for gx in (-.30, .0, .30):
            g = np.array([[gx * .8, .25], [gx * 1.0 + .0, .40], [gx * 1.04, .50], [gx * 1.0, .62], [gx * .78, .74]])
            if gx == 0: g[:, 0] = [0, .01, .01, .01, 0]
            cel.line(B(spl(g, n=5)), lw * .7, ln, (.05, .05), .2, seed=sd + 7 + int(gx * 10), alpha=.95 if gx else .7)
        # cap and chimney
        kp = B(cap)
        cel.fill(kp, tin)
        cel.shade(B(np.array([[side * -.02, .72], [side * -.02, 1.02], [side * -.5, 1.02], [side * -.5, .72]])), tin_sh, within=kp)
        cel.fill(B(np.array([[-.23, .755], [-.12, .78], [.12, .78], [.23, .755], [.25, .74], [-.25, .74]])), mix(tin_dk, warm, .45 * lit), .9)
        cel.line(np.vstack([kp, kp[:1]]), lw, ln, (0, 0), .2, seed=sd + 8)
        for vy in (.905, .935):
            cel.line(B(np.array([[-.07, vy], [.07, vy]])), lw * .5, tin_dk, (.2, .2), .1, seed=sd + 9, alpha=.8)
        if snow > 0:
            sn = B(spl(np.array([[-.14, .99], [-.10, 1.0 + .05 * snow], [0, 1.0 + .07 * snow], [.10, 1.0 + .05 * snow], [.14, .99], [0, .985]]), closed=True, n=5))
            cel.fill(sn, mix(rgb('#d8d6ee'), warm, .15)); cel.line(sn, lw * .5, mix(ln, rgb('#7c7eb4'), .5), (.3, .3), .2, seed=sd + 10, alpha=.7)
            sn2 = B(spl(np.array([[-.26, .765], [-.2, .80 + .03 * snow], [-.13, .86], [-.14, .80], [-.22, .765]]), closed=True, n=4))
            cel.fill(sn2, rgb('#b4b4dc'))
        if -.6 <= bail <= .6:
            cel.line(spl(bail_poly), lw * 1.05, ln, (.05, .05), .2, seed=sd + 1)
            cel.line(spl(bail_poly), lw * .45, mix(tin, warm, .3), (.1, .1), .1, seed=sd + 2, alpha=.8)
            for e in (bail_poly[0], bail_poly[-1]):
                cel.fill(np.array([e + [math.cos(a) * lw * 1.3, math.sin(a) * lw * 1.3] for a in np.linspace(0, 6.28, 8)]), tin_dk)
    return fn, pts


def lantern_hung(grip, h, swing=0.0, **kw):
    """the lantern hanging from its bail at `grip` (screen px), swung by `swing` rad (+ = the foot to screen left,
    as when the carrier walks right to left).  Other arguments as lantern_fn; the bail is up."""
    grip = np.asarray(grip, float)
    U = np.array([math.sin(-swing), -math.cos(-swing)])
    base = grip - U * h * (.80 + BAIL_REL)
    kw['bail'] = 0.0
    return lantern_fn(base, h, tilt=-swing, **kw)


def composite(img, fn, pad_box):
    """run a cel fn over the box (x0, y0, x1, y1) and composite it into img (float RGB, in place)"""
    x0, y0, x1, y1 = [int(v) for v in pad_box]
    Hh, Ww = img.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Ww), min(y1, Hh)
    if x1 <= x0 or y1 <= y0: return img
    cel = Cel(x1 - x0, y1 - y0, x0, y0)
    fn(cel)
    s = cel.rgba()
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - s[..., 3:4]) + s[..., :3]
    return img


def lantern(img, base, h, **kw):
    """lantern_fn composited into img; returns its points"""
    fn, pts = lantern_fn(base, h, **kw)
    m = h * (BAIL_REL + .5)
    b = np.asarray(base, float)
    composite(img, fn, (b[0] - m - h * .4, b[1] - h - m - h * .3, b[0] + m + h * .4, b[1] + m * .5))
    return pts


# ------------------------------------------------------------------ the fish
def fish_fn(head, tail, width, bend=0.0, light=None, amb='#2e2236', seed=0, f=0, lw=None, wet=1.0, flip=False):
    """a small silver fish from its nose `head` to the fork of its tail `tail` (screen px), `width` px at the deepest.
    bend: curvature (+ bows its back to the left of the head->tail direction); flip mirrors which side is the back.
    -> (fn(cel), pts)"""
    head, tail = np.asarray(head, float), np.asarray(tail, float)
    ax = tail - head; L = float(np.hypot(*ax)) + 1e-9
    a = ax / L; n = np.array([a[1], -a[0]]) * (-1 if flip else 1)     # n: toward the back (dorsal)
    d = f - f % 2
    rr = np.random.default_rng(9300 + seed * 17 + d // 2)
    Ld, Lc, La = _light(light)
    ambc = rgb(amb) if isinstance(amb, str) else np.asarray(amb, f32)
    lw = lw if lw is not None else float(np.clip(.9 + width * .05, 1.1, 2.6))
    ln = rgb(LINE)

    def P(t, s):
        """t along the body 0 nose .. 1 fork; s across in half-widths (+ back)"""
        t = np.asarray(t, float); s = np.asarray(s, float)
        sag = bend * L * .18 * np.sin(np.pi * t)
        out = head[None] + (t * L)[..., None] * a + ((s * width * .5) + sag)[..., None] * n
        return out[0] if out.ndim == 2 and np.ndim(t) == 0 and np.ndim(s) == 0 else out

    tt = np.linspace(0, .84, 18)
    prof_b = np.sin(np.clip(tt / .84, 0, 1) * np.pi) ** .7 * (1 - .55 * tt)
    prof_b = np.maximum(prof_b, .14)
    prof_b[0] = .05
    back = P(tt, prof_b * 1.05)
    belly = P(tt[::-1], -prof_b[::-1] * .95)
    body = np.vstack([back, belly])
    tailfin = np.vstack([P(.82, .16), P(.98, .60), P(.93, .12), P(1.0, .0), P(.93, -.12), P(.98, -.60), P(.82, -.16)])
    dorsal = np.vstack([P(.36, .80), P(.46, 1.22), P(.58, .62)])
    backtone = mix(rgb('#5a7088'), Lc, .18 * La)
    belly_c = mix(rgb('#d8dce6'), Lc, .28 * La)
    shadow = mix(rgb('#7a8098'), ambc, .3)
    lit_side = 1.0 if (Ld @ n) < 0 else -1.0                # the light from the belly side lights the belly

    def fn(cel):
        sd = seed * 7 + d // 2
        B = lambda Q: _boil(rr, Q, .25)
        tf = B(spl(tailfin, closed=True, corners=(1, 3, 5), n=4))
        cel.fill(tf, mix(backtone, belly_c, .3))
        cel.line(np.vstack([tf, tf[:1]]), lw * .8, ln, (0, 0), .2, seed=sd + 1)
        for q in (-.35, 0.0, .35):
            cel.line(np.vstack([P(.86, q * .3), P(.97, q * 1.2)]), lw * .4, shadow, (.1, .3), .1, seed=sd + 2, alpha=.6)
        dp = B(spl(dorsal, n=4)); cel.fill(np.vstack([dp, P(.46, .5)]), backtone)
        bp = B(spl(body, closed=True, corners=(0,), n=4))
        cel.fill(bp, belly_c)
        bk = B(np.vstack([P(tt, prof_b * 1.05), P(tt[::-1], prof_b[::-1] * .1 + .05)]))
        cel.shade(bk, backtone, within=bp)
        # one hard shadow along the side away from the light, a wet highlight on the lit side
        if lit_side > 0:
            cel.shade(B(np.vstack([P(tt, prof_b * .1 - .05), P(tt[::-1], -prof_b[::-1] * 1.2)])), shadow, within=bp, alpha=.55)
        cel.line(B(P(np.linspace(.12, .78, 10), np.full(10, .18))), lw * .45, mix(belly_c, rgb('#ffffff'), .5), (.2, .3), .1, seed=sd + 3, alpha=.6 * wet)
        cel.line(B(P(np.linspace(.18, .80, 10), np.full(10, -.05))), lw * .4, mix(backtone, belly_c, .5), (.2, .3), .1, seed=sd + 4, alpha=.7)
        cel.line(np.vstack([bp, bp[:1]]), lw, ln, (0, 0), .2, seed=sd + 5)
        # gill, pectoral fin, eye
        cel.line(B(np.vstack([P(.2, .55), P(.24, 0), P(.2, -.55)])), lw * .55, ln, (.2, .2), .1, seed=sd + 6, alpha=.75)
        pf = B(np.vstack([P(.27, -.15), P(.38, -.55), P(.32, -.12)]))
        cel.fill(pf, mix(belly_c, backtone, .4)); cel.line(pf, lw * .45, ln, (.2, .2), .1, seed=sd + 7, alpha=.7)
        e = P(.10, .22)
        er = max(1.0, width * .13)
        cel.fill(np.array([e + [math.cos(q) * er, math.sin(q) * er] for q in np.linspace(0, 6.28, 12)]), rgb('#14101a'))
        cel.fill(np.array([e + [math.cos(q) * er * .35 - er * .25, math.sin(q) * er * .35 - er * .3] for q in np.linspace(0, 6.28, 8)]), rgb('#f4f2ec'))
    pts = dict(head=head.copy(), tail=tail.copy(), mouth=P(.0, -.05), mid=P(.45, 0))
    return fn, pts


def fish(img, head, tail, width, **kw):
    fn, pts = fish_fn(head, tail, width, **kw)
    h_, t_ = np.asarray(head, float), np.asarray(tail, float)
    m = width * 2 + 10
    composite(img, fn, (min(h_[0], t_[0]) - m, min(h_[1], t_[1]) - m, max(h_[0], t_[0]) + m, max(h_[1], t_[1]) + m))
    return pts
