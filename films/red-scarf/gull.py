"""The young herring gull (and the adults): one model, drawn as cels from any angle.

Same drawing as the otter (verticals/anime/world/otter.py): a puppet of round primitives in body space
(f forward, u up, r the bird's right; standing height to the crown = 100 units), each body part one cel
piece (smooth union, flat fill + one hard shadow + rim) inked with the otter's tapered pencil strokes.
The wings are real wings: a skeleton (shoulder, elbow, wrist, hand) in a wing plane that folds against
the flank and opens out, carrying ten primaries, a row of secondaries and tertials and a covert plate,
each feather its own cel shape with its own shadow, so the primaries read as fingers when the wing opens.

  pts = draw(img, view, P, env, seed)   # composites into img, returns screen points (beak, feet, body, ...)
  view = otter.View(x, y, k, yaw, tilt, roll)   # ground point px, px per unit; yaw 0 = facing screen right
  env = GEnv(light, adult=False, ...)            # otter.Env with the gull's palette
"""
import math
import numpy as np, cv2
import otter as O
from otter import View, Ell, Cone, Sweep, Piece, render_piece, ink_piece, over_into, unit, rot, spl3
from lp.ink import Cel, spl
from lp.paint import rgb, mix
import otteract_scarf as SC

f32 = np.float32

# ------------------------------------------------------------------ palettes (CONTRACT.md, 新角色：小海鸥)
PAL = dict(body='#9a8a7c', body_sh='#6a5a58', body_hi='#c8b8a4',
           edge='#d8ccbc', edge_sh='#a29484',            # pale feather fringes (the mottling)
           tip='#4a3a38', tip_sh='#33282a',              # wing tips and tail band
           pale='#bcb0a4', pale_sh='#8a7c78',            # head and breast
           under='#b0a294', under_sh='#7e7070',          # underwing
           smudge='#a49688', smudge_sh='#766a68',        # the juvenile's dark eye smudge
           beak='#3a2c2e', beak_sh='#241a1c', beakb='#a87a7a', beakb_sh='#7a5458',
           leg='#b08080', leg_sh='#7e5658', mouth='#8a3a40', mouth_sh='#5a2228',
           eye='#1e1618', snow='#d8d6ee', snow_sh='#9a9ccc')
PAL_ADULT = dict(body='#f2f0ea', body_sh='#b8b8c8', body_hi='#ffffff',
                 edge='#f2f0ea', edge_sh='#b8b8c8',
                 tip='#2a2a30', tip_sh='#1a1a22',
                 pale='#f2f0ea', pale_sh='#b8b8c8',
                 under='#eeeef0', under_sh='#b0b4c4',
                 smudge='#f2f0ea', smudge_sh='#b8b8c8',
                 grey='#a8b0c0', grey_sh='#7a8298',
                 beak='#f0c040', beak_sh='#b88a28', beakb='#f0c040', beakb_sh='#b88a28', spot='#d8403a', spot_sh='#a02a2a',
                 leg='#e0a0a0', leg_sh='#a87070', mouth='#c05058', mouth_sh='#8a3038',
                 eye='#e8d890')
SCARF = dict(scarf=O.PAL['scarf'], scarf_sh=O.PAL['scarf_sh'])

STAND_U = 74.0           # model units from the soles to the crown (gull_scale px = STAND_U * k)


def lum3(c):
    return float(c[0] * .299 + c[1] * .587 + c[2] * .114)


class GEnv(O.Env):
    """otter.Env lighting, gull palette (the otter's Env looks its colours up in otter.PAL)"""

    def __init__(self, light=None, adult=False, **kw):
        super().__init__(light, **kw)
        self.adult = adult
        self.pal = dict(PAL_ADULT if adult else PAL); self.pal.update(SCARF)

    def colors(self, name):
        if name in self._cache: return self._cache[name]
        pal = self.pal
        base = rgb(pal[name]); sh = rgb(pal[name + '_sh']) if name + '_sh' in pal else base * .62
        a = self.amt
        lit = base * (1 - .42 * a) + base * self.col * 1.32 * .42 * a
        shd = sh * .86 + sh * self.amb * 1.9 * .14
        hi = rgb(pal[name + '_hi']) if name + '_hi' in pal else mix(base, np.ones(3, f32), .35)
        rim = mix(hi * (.55 + .7 * self.col), self.col * 1.02, .3 + .2 * a)
        if self.tint > 0:
            lb = .30 + .80 * lum3(base)
            keep = base * .45 + lb * .55
            lit = mix(lit, self.col * keep * 1.12, self.tint)
            shd = mix(shd, sh * .45 + self.amb * .5, self.tint * .8)
            rim = mix(rim, self.col * 1.1, self.tint)
        if self.dark > 0:
            dk = self.amb
            lit = mix(lit, dk * (.55 + .5 * lum3(base)), self.dark)
            shd = mix(shd, dk * .55, self.dark)
            rim = mix(rim, self.col * 1.1, self.dark * .6)
        out = (np.clip(lit, 0, 2).astype(f32), np.clip(shd, 0, 2).astype(f32), np.clip(rim, 0, 2).astype(f32))
        self._cache[name] = out
        return out


# ------------------------------------------------------------------ pose
WING = dict(spread=0.0, roll=0.0, sweep=0.0, bend=0.0, twist=0.0, droop=0.0, fan=1.0, mess=0.0,
            chord=1.0, crook=0.0)    # chord < 1: a narrower wing (gliding); crook: wrist forward, hand swept back
STAND = dict(
    body=(0.0, 25.5, 0.0), pitch=.22, roll=0.0, puff=0.0,          # body centre, front-up tilt, side roll, fluffed up
    head=(17.0, 60.0, 0.0), hyaw=0.0, hpitch=0.0, hroll=0.0,       # head centre (body space) and its turn
    gape=0.0, blink=0.0, squint=0.0, look=(0.0, 0.0), gulp=-1.0,   # gulp: lump on the throat, 0 top .. 1 down
    footL=(3.0, 0.0, -6.5), footR=(3.0, 0.0, 6.5), fyL=0.0, fyR=0.0, tuck=0.0,   # tuck 1: legs folded back in flight
    tail=0.0, tailfan=0.0, snow=0.0, shiver=(0.0, 0.0), slim=0.0)    # slim 1: feathers sleeked down in flight
for _s in 'LR':
    for _k, _v in WING.items(): STAND['w' + _s + '_' + _k] = _v


def pose(base=None, **kw):
    p = dict(STAND if base is None else base)
    for k_, v in kw.items():
        if k_.startswith('w_'):                  # w_spread=... sets both wings
            p['wL_' + k_[2:]] = v; p['wR_' + k_[2:]] = v
        else:
            p[k_] = v
    return p


def lerp(a, b, t):
    return O.lerp(a, b, t)


# ------------------------------------------------------------------ materials
def _bframe(P):
    """body-local rotation: pitch about r (front up), then roll about f"""
    return rot((0, 0, 1), P['pitch']) @ rot((1, 0, 0), P['roll'])


def mat_torso(Pl, Nl, Ul):
    f, u, r = Pl
    zig = 1.2 * np.sin(f * .55 + r * .3) + .6 * np.sin(r * .9 - f * .2)
    pale = (-u - 2.0 + zig + 6 * Nl[0]) * 1.4                       # breast and belly paler
    # scalloped mottling on the back and flanks: little crescents laid in rows along the body
    a = f * .36 + .5 * np.sin(r * .25); b = r * .40 + .3 * np.sin(f * .3)
    cres = .55 - np.abs(np.sin(a * 1.0) * np.cos(b * 1.0))
    return dict(pale=pale)


def mat_tail(Pl, Nl, Ul):
    f, u, r = Pl
    band = (-f - 33.0 + .8 * np.sin(r * .9)) * 1.4                  # dark terminal band
    tip = (-f - 41.5 + .6 * np.sin(r * 1.7)) * 2.5                  # a pale fringe at the very end
    return dict(tip=np.minimum(band, -tip), edge=tip)


def mat_head(adult):
    def m(Pl, Nl, Ul):
        f, u, r = Pl
        if adult: return {}
        # the dark smudge behind the eye, and faint streaks on the crown
        sm = 1.0 - np.sqrt(((f + 2.5) / 5.0) ** 2 + ((u - 1.0) / 3.4) ** 2) - .5 * (np.abs(r) < 8)
        # the first-winter head is streaked grey-brown on the crown, the nape and the ear coverts, the face and
        # throat paler: so in a warm close light (s5-s7) it stays the brown juvenile and never goes to a white mask
        # streaks run back over the crown and down the nape (fine stripes across the head's length), over a wash
        # that leaves only the face round the bill base and the throat pale
        wash = (u + 2.0) * .25 + (-f + 6.0) * .30
        st = wash + 1.1 * np.sin(u * 1.15 + .35 * np.sin(f * .6) + .2 * r) - .4
        return dict(smudge=sm * 3, body=st * 2.0)
    return m


def mat_beak(adult):
    def m(Pl, Nl, Ul):
        f, u, r = Pl
        if adult:
            return dict(spot=np.minimum((f - 19.5) * 1.5, (21.0 - np.abs(r) * 0 - f) * 1.5) + np.minimum(0, (-u - 3.6) * 2) * 0 - 4 * (u > -3.2))
        return dict(beakb=np.minimum((12.4 - f + .4 * np.sin(u * 2)) * 1.6, (-u - 2.6) * 2.0))
    return m


def mat_leg(Pl, Nl, Ul):
    return {}


# ------------------------------------------------------------------ wings
NPRI, NSEC, NTER = 10, 9, 3
L_HUM, L_ULN, L_HAND = 22.0, 30.0, 16.0
PRI_LEN = [33.0, 35.0, 38.0, 42.0, 46.0, 50.0, 53.0, 56.0, 57.0, 55.0]    # P1 (inner) .. P10 (outer)


def _smooth(t):
    t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)


def _rng_feather(side, i):
    return np.random.default_rng(9100 + (17 if side == 'L' else 3) * 101 + i)


def wing_geo(P, side, Rb, bc):
    """the wing's skeleton and every feather as a 3-D outline in body space.
    side 'L'/'R'.  Rb, bc: body rotation and centre.  Returns dict(feathers=[...], plate=poly3, n=normal, ...)"""
    g = lambda k_: P['w' + side + '_' + k_]
    sp, roll, sweep, bend, twist, droop, fan, mess = (g('spread'), g('roll'), g('sweep'), g('bend'), g('twist'),
                                                      g('droop'), g('fan'), g('mess'))
    chord, crook = P.get('w' + side + '_chord', 1.0), P.get('w' + side + '_crook', 0.0)
    sgn = 1.0 if side == 'R' else -1.0
    # staged unfolding: the arm opens first, the hand and primaries follow
    s1, s2, s3 = _smooth(sp * 1.6), _smooth(sp * 1.35 - .15), _smooth(sp * 1.25 - .25)
    a_h = 1.30 + (-.22 - 1.30) * s1            # humerus: back (folded) -> out, a touch forward
    a_u = -1.62 + (.10 + 1.62) * s2 - .45 * crook * s2     # ulna: forward (folded) -> out
    a_m = 1.48 + (-.30 - 1.48) * s3 + crook * s3            # hand: back -> out and forward (the carpal leads)
    d2 = lambda a: np.array([math.cos(a), math.sin(a)])
    S2 = np.zeros(2); E2 = S2 + d2(a_h) * L_HUM; W2 = E2 + d2(a_u) * L_ULN; H2 = W2 + d2(a_m) * L_HAND
    # the wing plane: x out, y back, z = the upper surface's normal.  Folded, the plane stands up on the flank
    fold = (1 - _smooth(sp * 1.5)) * (math.pi / 2 - .18)
    phi = roll - fold - .55 * droop
    Ax = np.array([0.0, math.sin(phi), math.cos(phi)])
    An = np.array([0.0, math.cos(phi), -math.sin(phi)])
    Ay = np.array([-1.0, 0.0, 0.0])
    if twist:
        # pitch the wing about its own span (angle of attack): + turns the upper surface toward the front
        Rt = rot(Ax, twist)
        Ay, An = Rt @ Ay, Rt @ An
    Rs = rot((0, 1, 0), -sweep)                 # sweep forward (+) about the vertical
    Ax, Ay, An = Rs @ Ax, Rs @ Ay, Rs @ An
    Rw = np.stack([Ax, Ay, An], 1)
    sh_local = np.array([6.0, 10.0 - 2.0 * droop, 12.5 - 1.5 * (1 - sp) + 1.0 * droop])
    mir = np.diag([1.0, 1.0, sgn])
    S = bc + Rb @ (mir @ sh_local)
    T = Rb @ mir @ Rw                           # wing plane -> body space

    def to3(x, y, z=0.0):
        return S + T @ np.array([x, y, z])

    feathers = []
    curl = lambda xy, L, s: bend * (s ** 2) * L * .35 + twist * .0
    # primaries: anchored along the hand, fanning from out (P10) to back (P1)
    for i in range(NPRI):
        q = i / (NPRI - 1)                      # 0 = P1 (inner), 1 = P10 (outer)
        rr = _rng_feather(side, i)
        base = W2 + (H2 - W2) * (.15 + .85 * q)
        a_open = 1.25 - 1.42 * q                # P1 points back, P10 out
        a_fold = 1.50 - .07 * q
        a = a_fold + (a_open - a_fold) * s3
        a += (q - .5) * .18 * (fan - 1) * s3 + mess * rr.uniform(-.12, .12) + .8 * crook * s3
        L = PRI_LEN[i] * (1 + mess * rr.uniform(-.08, .05)) * (chord + (1 - chord) * q)
        feathers.append(dict(kind='pri', i=i, b=base, a=a, L=L, w=7.4 - 1.2 * q, q=q))
    # secondaries along the ulna, tertials along the humerus
    for i in range(NSEC):
        q = i / (NSEC - 1)                      # 0 at the wrist .. 1 at the elbow
        rr = _rng_feather(side, 20 + i)
        base = W2 + (E2 - W2) * q
        a = (1.38 + .10 * q) * s2 + (1.52 + .03 * q) * (1 - s2) + mess * rr.uniform(-.1, .1)
        feathers.append(dict(kind='sec', i=i, b=base, a=a, L=(30.0 - 2.0 * q) * (1 + mess * rr.uniform(-.1, .05)) * chord, w=8.6, q=q))
    for i in range(NTER):
        q = i / max(1, NTER - 1)
        base = E2 + (S2 - E2) * (.15 + .55 * q)
        a = (1.62 + .12 * q) * s1 + 1.55 * (1 - s1)
        feathers.append(dict(kind='ter', i=i, b=base, a=a, L=(26.0 - 4.0 * q) * chord, w=9.0, q=q))
    polys = []
    for fd in feathers:
        b, a, L, w = fd['b'], fd['a'], fd['L'], fd['w']
        dv = d2(a); nv = np.array([-dv[1], dv[0]])
        n = 11
        s = np.linspace(0, 1, n)
        prof = np.sqrt(np.clip(1 - np.clip((s - .2) / .8, 0, 1) ** 2.2, 0, 1)) * (.62 + .38 * np.clip(s / .2, 0, 1))
        if fd['kind'] == 'pri':
            # outer primaries narrow toward the tip (emargination): fingers when open
            prof = prof * (1 - .35 * fd['q'] * np.clip((s - .45) / .4, 0, 1) * s3)
        wo, wi = .36 * w * prof, .64 * w * prof
        rach = b[None] + np.outer(s * L, dv)
        z = bend * (s ** 2) * L * .45 * (1 if fd['kind'] == 'pri' else .5)
        left = rach + np.outer(wo, -nv); right = rach + np.outer(wi, nv)
        ring2 = np.vstack([left, right[::-1]])
        zz = np.r_[z, z[::-1]]
        P3 = np.array([to3(p[0], p[1], zz_) for p, zz_ in zip(ring2, zz)])
        tip3 = to3(*(b + dv * L), z[-1])
        fd.update(poly=P3, tip=tip3, rach=np.array([to3(p[0], p[1], zz_) for p, zz_ in zip(rach, z)]))
        polys.append(fd)
    # the covert plate: from the leading edge (shoulder, elbow, wrist, hand) back over the feather bases,
    # its trailing edge scalloped by the greater coverts
    lead = [S2 + np.array([-1.0, -3.5]), E2 + np.array([.5, -4.5]) * (1 - .5 * (1 - s2)), W2 + np.array([1.5, -3.2]), H2 + d2(a_m - 1.2) * 2.4 + d2(a_m) * 2.0]
    trail = []
    for fd in reversed(polys):
        if fd['kind'] == 'pri' and fd['q'] > .55: continue
        dv = d2(fd['a'])
        frac = .44 if fd['kind'] == 'pri' else .56
        trail.append(fd['b'] + dv * fd['L'] * frac)
    trail = trail[::-1]
    # order the trail from hand to shoulder
    pri_t = [p for p in trail[:0]]
    tr = np.array(trail)
    # sort along the wing from the hand to the body by projecting onto the leading edge direction
    lead_arr = np.array(lead)
    dl = lead_arr[-1] - lead_arr[0]
    order = np.argsort(-(tr @ dl))
    tr = tr[order]
    plate2 = np.vstack([lead_arr, tr, S2[None] + d2(1.65)[None] * 11.0])
    plate3 = np.array([to3(p[0], p[1], .6) for p in plate2])
    nrm = T @ np.array([0, 0, 1.0])
    return dict(feathers=polys, plate=plate3, plate2=plate2, n=nrm, S=S, E=to3(*E2), W=to3(*W2), H=to3(*H2), T=T, to3=to3,
                tipP=polys[NPRI - 1]['tip'], spread=sp, side=side, bend=bend, mess=mess)


def _feather_colors(env, fd, adult, under):
    if under:
        return 'under' if fd['kind'] != 'pri' or fd['q'] < .5 else ('tip' if not adult else 'under')
    if adult:
        return 'tip' if (fd['kind'] == 'pri' and fd['q'] > .35) else 'grey'
    return {'pri': 'tip', 'sec': 'tip', 'ter': 'body'}[fd['kind']]


def wing_layer(V, wg, env, k, lw, seed, adult=False, detail=True):
    """-> fn(cel) drawing the wing feathers and covert plate, and the wing's screen depth"""
    nz = V.d(wg['n'])[2]
    under = nz < 0
    nsc = V.d(wg['n']); nsc = nsc if not under else -nsc
    L = env.L
    ndl0 = float(nsc @ L)
    feathers = wg['feathers']
    order = sorted(feathers, key=lambda fd: ({'pri': 0, 'sec': 1, 'ter': 2}[fd['kind']], -fd['i'] if fd['kind'] == 'pri' else fd['i']))
    if under: order = order[::-1]
    lc = env.line
    rr = np.random.default_rng(seed * 13 + (7 if wg['side'] == 'L' else 3))

    s3f = wg['spread']

    def fn(cel):
        bnd = wg['bend']
        for fd in order:
            p = V.p(fd['poly'])[:, :2]
            p = p + rr.normal(0, .35, p.shape)                    # boil, seeded by the drawing
            if len(p) < 4: continue
            mname = _feather_colors(env, fd, adult, under)
            lit, shd, rim = env.colors(mname)
            # each feather twists a little: its own shading (the fingers read against each other)
            tw_ = .10 * math.sin(fd['i'] * 1.7 + (1 if fd['kind'] == 'pri' else 2)) + (.18 * bnd * fd['q'] if fd['kind'] == 'pri' else 0)
            lit_ = ndl0 + tw_ > env.thr
            c = lit if lit_ else shd
            cel.fill(p, c)
            n2 = len(p) // 2
            if detail and k > .5:
                # a pale fringe along the trailing vane and at the tip (juvenile), white mirrors on adult P9-P10
                if not adult and fd['kind'] in ('sec', 'ter', 'pri') and not under:
                    ec = env.colors('edge')[0 if lit_ else 1]
                    rgt = p[n2:][::-1]
                    tipz = np.vstack([p[n2 - 3:n2], rgt[-3:][::-1]])
                    if fd['kind'] != 'pri':
                        cel.fill(np.vstack([p[n2 - 4:n2], p[n2:n2 + 4]]), ec, .9)
                if adult and fd['kind'] == 'pri' and fd['q'] > .8 and not under:
                    m = fd['rach'][-3]
                    mc = V.p(m)[:2]
                    rr_ = max(1.0, 1.6 * k)
                    th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
                    cel.fill(mc[None] + np.c_[np.cos(th), np.sin(th)] * rr_, env.colors('body')[0])
                if adult and fd['kind'] == 'sec' and not under:
                    cel.fill(np.vstack([p[n2 - 3:n2], p[n2:n2 + 3]]), env.colors('body')[0], .95)
            # ink: the outline open at the base, heavier for the outer primaries
            if k > .25:
                w = lw * (.62 if fd['kind'] != 'pri' else .62 + .3 * fd['q'])
                if fd['kind'] == 'pri' and (s3f > .35 or fd['q'] > .7):
                    ol = np.vstack([p[2:n2], p[n2:-2]])
                else:
                    ol = np.vstack([p[n2 - 4:n2], p[n2:n2 + 3]])
                cel.line(ol, max(.55, w), lc, (.2, .2), .2, seed=seed * 5 + fd['i'] * 3 + len(fd['kind']), tremor=.2, alpha=.92)
        # covert plate on top
        pl = V.p(wg['plate'])[:, :2]
        messy = wg.get('mess', 0.0) > .2
        if messy:
            # the ruffled wing: its feathers point every way, so the plate's trailing edge would cross itself; draw the
            # plate as the hull it covers
            pl = cv2.convexHull(pl.astype(np.float32)).reshape(-1, 2).astype(float)
        pl = spl(pl, closed=True, n=6)
        pl = pl + rr.normal(0, .3, pl.shape)
        mname = 'under' if under else ('grey' if adult else 'body')
        lit, shd, rim = env.colors(mname)
        lit_ = ndl0 > env.thr - .05
        cel.fill(pl, lit if lit_ else shd)
        if not under and detail and k > .6 and not messy:
            # a cast shadow of the coverts on the flight feathers is in the plate's own trailing scallops;
            # pale fringes on the coverts: a few scallop rows (juvenile), nothing on the adult
            if not adult:
                ec = env.colors('edge')[0 if lit_ else 1]
                for row in (.35, .62):
                    pts = []
                    for fd in feathers:
                        if fd['kind'] == 'pri' and fd['q'] > .6: continue
                        b2 = fd['b']; dv = np.array([math.cos(fd['a']), math.sin(fd['a'])])
                        pts.append(wg['to3'](*(b2 + dv * fd['L'] * row * .55), .7))
                    pts = np.array(pts)
                    sp_ = V.p(pts)[:, :2]
                    for j in range(len(sp_) - 1):
                        a_, b_ = sp_[j], sp_[j + 1]
                        mid = (a_ + b_) / 2; d_ = b_ - a_; nn = np.array([-d_[1], d_[0]])
                        nn = nn / (np.hypot(*nn) + 1e-6) * min(np.hypot(*d_) * .35, 3.0 * k)
                        arc = spl(np.array([a_, mid + nn, b_]), n=6)
                        cel.line(arc, max(.6, lw * .45), ec, (.3, .3), .1, seed=seed + j * 7 + int(row * 10), alpha=.85)
            # a rim of light on the leading edge
            if lit_ and env.rim > 0:
                le = V.p(np.array([wg['S'], wg['E'], wg['W'], wg['H']]))[:, :2]
                cel.line(spl(le, n=6), max(.8, lw * .7), rim, (.3, .3), .1, seed=seed + 99, alpha=.55 * env.rim)
        cel.line(np.vstack([pl, pl[:1]]), lw * .85, lc, (.12, .12), .2, seed=seed * 3 + 41, tremor=.2)
    zs = V.p(np.vstack([wg['plate'], wg['tipP'][None]]))[:, 2]
    return fn, float(zs.mean())


# ------------------------------------------------------------------ the body
def build(P, V, adult=False):
    bc = np.array(P['body'], float); Rb = _bframe(P)
    B = lambda q: bc + Rb @ np.asarray(q, float)
    fr_b = (V.p([0, 0, 0]), V.M)
    puff = P['puff']
    pieces = []
    rs = 1 + .10 * puff
    sl = P.get('slim', 0.0)
    ry, rz = rs * (1 - .30 * sl), rs * (1 - .26 * sl)      # sleeked: the torso thins, its length stays
    # ---- torso: a full drop, breast forward and low, the rump narrowing into the tail
    hd = np.array(P['head'], float)
    neck_base = B([13.0, 9.0, 0])
    fr_l = (V.p(bc), V.M @ Rb)
    tor = [Ell(B([0, 0, 0]), (25.0 * rs, 18.0 * ry, 17.0 * rz), Rb, mat_torso, fr_l),
           Ell(B([11.0, -2.0 + 2.0 * sl, 0]), (14.0 * rs, 15.5 * ry, 15.0 * rz), Rb, mat_torso, fr_l),
           Ell(B([-3.0, -6.5 + 3.0 * sl, 0]), (19.0 * rs, 12.0 * ry, 15.0 * rz), Rb, mat_torso, fr_l),
           Cone(B([-14.0, 2.0, 0]), B([-27.0, 4.0, 0]), 11.5 * ry, 5.0, mat_torso, fr_l),
           Cone(neck_base, hd + Rb @ [-3.0, -6.0, 0], 10.5 * ry, 9.0 - 1.5 * sl, mat_torso, fr_l)]
    if P['gulp'] >= 0:
        # a lump on the throat that travels down the neck
        gq = P['gulp']
        a_, b_ = hd + Rb @ [2.0, -9.0, 0], neck_base + Rb @ [4.0, 2.0, 0]
        gc = a_ + (b_ - a_) * gq
        tor.append(Ell(gc, (6.5, 6.0, 7.5), Rb, mat_torso, fr_l))
    pieces.append(Piece('torso', tor, 'body', k=4.5, kz=2.0, jag=.12, tuft_amp=.75 + .6 * puff, tuft_freq=.30,
                        tufts=(lambda PL: .9 * np.clip((-PL[1] - 6) / 5, 0, 1) + .7 * np.clip((PL[0] - 14) / 6, 0, 1)
                               + .25 * puff * np.clip((PL[1] + 4) / 8, 0, 1)) if not adult else None))
    # ---- tail: a flat fan behind the rump
    tp = P['tail']; tf = P['tailfan']
    Rt = Rb @ rot((0, 0, 1), -.12 + tp)
    tc = B([-27.0, 4.0, 0]) + Rt @ [-10.0, 0, 0]
    fr_t = (V.p(B([0, 0, 0])), V.M @ Rb)
    pieces.append(Piece('tail', [Ell(tc, (13.0, 2.6, 7.5 + 3.5 * tf), Rt, mat_tail if not adult else None, fr_t),
                                 Cone(B([-22.0, 3.0, 0]), tc + Rt @ [4.0, 0, 0], 7.0, 4.5, mat_tail if not adult else None, fr_t)],
                        'body', k=1.5, lifts=3))
    # ---- legs and webbed feet (folded back under the tail in flight)
    tuck = P['tuck']
    for s_, key in (((-1, 'L'), (1, 'R')) if tuck < .95 else ()):     # in flight the feet are drawn up into the belly
        hip = B([2.0, -11.0, s_ * 5.5])          # the knee is hidden in the belly feathers
        ft = np.array(P['foot' + key], float)
        ft_t = B([-24.0, -5.0, s_ * 3.5])
        ft = ft * (1 - tuck) + ft_t * tuck
        an = ft + np.array([0, 2.4, 0])
        kn = hip + (an - hip) * .12
        fy = P['fy' + key]
        fd = unit([math.cos(fy) * (1 - tuck) - tuck, -.05 - .3 * tuck, math.sin(fy) * (1 - tuck) + s_ * .12])
        Rfd = O.frame_from(fd); lat = Rfd[:, 2]
        prim = [Cone(kn, an, 1.9, 1.45, None, fr_b),
                Ell(an + fd * 3.0 + [0, -1.4, 0], (3.6, 1.0, 2.2), Rfd, None, fr_b)]
        for q in (-1.0, 0.0, 1.0):
            d_ = unit(fd + lat * q * .62)
            prim.append(Cone(an + fd * 1.5 + [0, -1.6, 0], an + d_ * 8.5 + [0, -1.9, 0], 1.15, .75, None, fr_b))
        # the web between the toes
        prim.append(Ell(an + fd * 5.2 + [0, -1.9, 0], (3.4, .7, 4.0), Rfd, None, fr_b))
        pc = Piece('leg' + key, prim, 'leg', k=.8, roots=[(kn, 3.2)], rim=.6)
        pc.foot = an + fd * 4.0 + [0, -2.4, 0]
        pieces.append(pc)
    # ---- head: round, a little big; the eye in its front half
    Rh = Rb @ rot((0, 1, 0), P['hyaw']) @ rot((0, 0, 1), P['hpitch']) @ rot((1, 0, 0), P['hroll'])
    H = lambda q: hd + Rh @ np.asarray(q, float)
    fr_h = (V.p(hd), V.M @ Rh)
    # not a ball: a longer, lower skull with a sloping forehead that runs down into the base of the bill, and a
    # rounder nape behind; the loral wedge fills the step between the brow and the bill
    Rf = Rh @ rot((0, 0, 1), -.42)
    hp = [Ell(H([-.5, .3, 0]), (14.6, 12.4, 12.6), Rh, mat_head(adult), fr_h),
          Ell(H([4.5, -3.5, 0]), (10.5, 9.5, 11.0), Rh, mat_head(adult), fr_h),
          Ell(H([-4.5, -2.5, 0]), (10.8, 10.4, 11.6), Rh, mat_head(adult), fr_h),
          Ell(H([8.2, 2.2, 0]), (9.8, 6.6, 8.6), Rf, mat_head(adult), fr_h),
          Ell(H([11.0, -1.0, 0]), (5.6, 5.0, 6.4), Rf, mat_head(adult), fr_h)]
    pieces.append(Piece('head', hp, 'pale', k=2.4, kz=1.2, tuft_amp=1.1, tuft_freq=.42, jag=.1,
                        tufts=(lambda PL: np.clip((PL[1] - 7.0) / 4, 0, 1) * np.clip((2 - PL[0]) / 6, 0, 1)) if not adult else None))
    # ---- beak: upper mandible with a small hook, lower mandible on a hinge (gape)
    gp = P['gape']
    up = [Cone(H([9.5, -1.4, 0]), H([24.5, -3.4, 0]), 3.9, 1.25, mat_beak(adult), fr_h),
          Ell(H([24.6, -4.3, 0]), (1.7, 1.9, 1.15), Rh @ rot((0, 0, 1), -.5), mat_beak(adult), fr_h),
          Ell(H([11.5, -2.4, 0]), (3.6, 3.0, 3.4), Rh, mat_beak(adult), fr_h)]
    pieces.append(Piece('beak', up, 'beak', k=.9, lw=.85, rim=.6))
    Rj = Rh @ rot((0, 0, 1), -gp * .75)
    piv = H([9.0, -3.6, 0])
    J = lambda q: piv + Rj @ np.asarray(q, float)
    fr_j = (V.p(piv), V.M @ Rj)
    lo = [Cone(J([.5, -.6, 0]), J([14.0, -.4, 0]), 2.9, .9, mat_beak(adult), fr_j),
          Ell(J([11.0, -1.4, 0]), (2.2, 1.4, 1.0), Rj, mat_beak(adult), fr_j)]   # the gonys angle
    pieces.append(Piece('jaw', lo, 'beak', k=.8, lw=.8, rim=.5))
    geo = dict(bc=bc, Rb=Rb, B=B, hd=hd, Rh=Rh, H=H, J=J, piv=piv, fr_b=fr_b, neck=neck_base)
    return pieces, geo


def ell_surface(c, radii, Rm, dirv):
    return O.ell_surface(c, np.asarray(radii, float), Rm, dirv)


def draw_eye(cel, V, geo, P, env, s, k, lw, adult=False):
    """a round dark eye with a glint (the otter's drawing), lids for the shiver, the blink and the squint"""
    H, Rh = geo['H'], geo['Rh']
    c, n = ell_surface(H([0, 0, 0]), (14.2, 13.2, 13.0), Rh, [.46, .22, s * .86])
    c = c + n * .3
    ns = V.d(n)
    if ns[2] < .12: return None
    t1 = unit(Rh @ [1, 0, 0] - n * ((Rh @ [1, 0, 0]) @ n))
    t2 = unit(np.cross(n, t1)); t2 = t2 if t2 @ (Rh @ [0, 1, 0]) > 0 else -t2
    a, b = 2.9, 3.2
    E = lambda u, v: V.p(c[None] + np.outer(np.atleast_1d(u) * a, t1) + np.outer(np.atleast_1d(v) * b, t2))[:, :2]
    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    outline = E(np.cos(th), np.sin(th))
    area = abs(np.sum(outline[:, 0] * np.roll(outline[:, 1], 1) - outline[:, 1] * np.roll(outline[:, 0], 1))) / 2
    if area < 3:
        return dict(c=V.p(c)[:2])
    bl, sq = P['blink'], P['squint']
    lx, ly = P['look']
    lid = 1 - 2.0 * bl
    low = -1 + 1.3 * sq
    if area < 30:
        # small: a dot and a glint
        if bl < .6:
            cel.fill(outline, O.env_eye(env, '#1e1618'))
            g = E(np.array([.3]), np.array([.35]))[0]
            cel.fill(g[None] + np.c_[np.cos(th), np.sin(th)] * max(.6, .5 * k), env.glint)
        else:
            cel.line(E(np.linspace(-1, 1, 7), np.zeros(7) - .1), max(.8, lw * .9), env.line, (.2, .2), .1, seed=int(s * 7 + 50))
        return dict(c=V.p(c)[:2])
    if bl < .92 and lid - low > .15:
        cel.ctx.save(); cel.clip(outline)
        cel.fill(outline, O.env_eye(env, '#1e1618' if not adult else '#2a2420'))
        ic = np.array([lx * .25, ly * .2])
        if adult:
            cel.fill(E(ic[0] + .78 * np.cos(th), ic[1] + .78 * np.sin(th)), O.env_eye(env, '#e8d890'))
            cel.fill(E(ic[0] + .34 * np.cos(th), ic[1] + .34 * np.sin(th)), O.env_eye(env, '#100a0c'))
        else:
            cel.fill(E(ic[0] + .74 * np.cos(th), ic[1] - .2 + .6 * np.sin(th)), O.env_eye(env, '#3a2622'))
            cel.fill(E(ic[0] + .55 * np.cos(th), ic[1] + .05 + .55 * np.sin(th)), O.env_eye(env, '#0e0a0c'))
        J = np.array([V.d(t1)[:2] * a, V.d(t2)[:2] * b]).T
        try:
            uv = np.linalg.solve(J, np.array(env.L2)); uv = uv / (np.linalg.norm(uv) + 1e-6)
        except np.linalg.LinAlgError:
            uv = np.array([.5, .5])
        g0 = ic * .5 + uv * .40 + [0, .14]
        cel.fill(E(g0[0] + .32 * np.cos(th), g0[1] + .34 * np.sin(th)), env.glint)
        g1 = ic * .5 - uv * .36 + [0, -.32]
        cel.fill(E(g1[0] + .14 * np.cos(th), g1[1] + .13 * np.sin(th)), mix(env.col, env.glint, .5), .9)
        if bl > .02 or sq > .02:
            fu = env.colors('pale')[0]
            uu = np.linspace(-1.3, 1.3, 21)
            if bl > .02: cel.fill(np.vstack([E(uu, lid + .12 * (1 - uu ** 2) * bl), E(uu[::-1], np.full(21, 1.6))]), fu)
            if sq > .02: cel.fill(np.vstack([E(uu, low + .35 * (1 - uu ** 2) * sq), E(uu[::-1], np.full(21, -1.6))]), fu)
        cel.ctx.restore()
        uu = np.linspace(-1, 1, 19)
        if bl > .02:
            yy = lid + .12 * (1 - uu ** 2) * bl
            cel.line(E(uu * 1.05, yy), lw * 1.2, env.line, (.15, .25), .2, seed=int(s * 7 + 50))
        else:
            tt_ = np.linspace(.15, np.pi - .15, 16)
            cel.line(E(np.cos(tt_) * 1.06, np.sin(tt_) * 1.06), lw * 1.15, env.line, (.2, .3), .2, seed=int(s * 7 + 50),
                     wfun=lambda t: .5 + .8 * np.sin(np.pi * t) ** .5)
        if sq > .02:
            cel.line(E(uu * .95, low + .35 * (1 - uu ** 2) * sq), lw * .8, env.line, (.3, .3), .2, seed=int(s * 7 + 51))
    else:
        uu = np.linspace(-1.05, 1.05, 17)
        yy = -.15 - .35 * (1 - uu ** 2) + .8 * sq * (1 - uu ** 2)
        cel.line(E(uu, yy), lw * 1.25, env.line, (.25, .25), .2, seed=int(s * 7 + 52), wfun=lambda t: .5 + .9 * np.sin(np.pi * t) ** .6)
    return dict(c=V.p(c)[:2])


def mouth_layer(V, geo, P, env, k, lw):
    """the open mouth between the mandibles (pink inside, a dark throat)"""
    gp = P['gape']
    if gp < .08: return None
    H, J = geo['H'], geo['J']
    up = V.p(np.array([H([9.0, -3.2, 0]), H([16.0, -4.4, 0]), H([22.0, -4.8, 0])]))[:, :2]
    lo = V.p(np.array([J([13.0, -.2, 0]), J([7.0, -.4, 0]), J([1.0, -.5, 0])]))[:, :2]
    poly = spl(np.vstack([up, lo]), closed=True, n=5)

    def fn(cel):
        cel.fill(poly, env.colors('mouth')[0])
        th = V.p(np.array([H([10.5, -4.4, 0]), J([3.5, .4, 0]), J([1.5, 0.0, 0])]))[:, :2]
        cel.fill(th, env.colors('mouth')[1], .9)
    return fn


def snow_layer(V, geo, P, env, k, lw, seed):
    """flakes caught on the back and the crown"""
    amt = P['snow']
    if amt <= 0: return None
    B, H = geo['B'], geo['H']
    rr = np.random.default_rng(4040)
    spots = []
    for i in range(int(9 * amt) + 2):
        f_ = rr.uniform(-16, 12); r_ = rr.uniform(-7, 7)
        spots.append((B([f_, (16.0 + 2.5 * math.cos(f_ / 14)) * (1 + .10 * P['puff']), r_]), rr.uniform(1.6, 3.4)))   # sits on the fluffed surface
    vd = V.M.T @ np.array([0, 0, 1.0])
    spots = [(c, r_) for c, r_ in spots if unit(c - geo['bc'] + [0, 6.0, 0]) @ vd > .05]
    # flakes on the back that the head stands in front of are hidden by it
    hp = V.p(geo['hd'])
    spots = [(c, r_) for c, r_ in spots
             if not (np.hypot(*(V.p(c)[:2] - hp[:2])) < 14.5 * k and V.p(c)[2] < hp[2])]
    # a few flakes on the crown and the nape too, where a bird seen from the front still shows them
    hd = np.asarray(geo['hd'], float)
    for i in range(int(6 * amt)):
        q = np.array([rr.uniform(-9, 3), 0.0, rr.uniform(-7, 7)])
        q[1] = math.sqrt(max(0.0, 1 - (q[0] / 14.2) ** 2 - (q[2] / 13.0) ** 2)) * 13.2 + .6
        c = H(q)
        if unit(c - hd) @ vd > .1:
            spots.append((c, rr.uniform(1.8, 3.0)))
    lit, shd, _ = env.colors('snow')

    def fn(cel):
        for j, (c, r_) in enumerate(spots):
            p = V.p(c)
            th = np.linspace(0, 2 * np.pi, 9, endpoint=False)
            rad = r_ * k * (1 + .25 * np.sin(th * 3 + j))
            poly = p[None, :2] + np.c_[np.cos(th) * rad, np.sin(th) * rad * .62]
            cel.fill(poly, shd)
            cel.fill(poly + [0, -.25 * r_ * k], lit)
    return fn


# ------------------------------------------------------------------ the red scarf on the gull
# The scarf is the otter lane's soft knitted band (otteract_scarf): its centre line is laid round the bird in body
# space, projected, and the parts facing us are drawn as 2D bands (SC.band_fn) with the free ends hanging off them
# as chains (SC.held) that swing with breath, wind and the bird's motion.  Width and length come from the otter's
# standing height Hs (CONTRACT: 70 cm, 1.75 x the otter): width SC.WIDTH_REL * Hs, length SC.SCARF_REL * Hs.
GULL_OF_OTTER = .7          # CONTRACT (世界设定表, 小海鸥): standing height 0.7 x the otter's, when the shot gives no Hs


def _scarf_size(V, Hs):
    if not Hs: Hs = V.k * STAND_U / GULL_OF_OTTER
    return SC.WIDTH_REL * Hs, SC.SCARF_REL * Hs


def _runs(vis):
    runs, cur = [], []
    for i, v in enumerate(vis):
        if v: cur.append(i)
        elif cur: runs.append(cur); cur = []
    if cur: runs.append(cur)
    return runs


def _arclen(p):
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


def _wind3(wind):
    """screen wind (dx, dy, strength) for SC.held; an old body-space (f, u) push is taken as a sideways screen push"""
    if wind is None: return (0.0, 0.0, 0.0)
    if len(wind) == 3: return tuple(float(x) for x in wind)
    f_, u_ = wind
    return (float(f_), -float(u_), float(min(1.0, math.hypot(f_, u_))))


def scarf_wrap_layers(P, V, geo, env, w_wrap=1.0, t=0.0, wind=None, Hs=None, seed=0):
    """the scarf wrapped round the hurt bird like a shawl round a child: the middle of the band across the back over
    the shoulders, the two halves round the flanks (holding both folded wings in, the hurt left one too), crossing
    on the breast, the two ends hanging down the front with their fringes.
    w_wrap 0..1: the wrapping itself (s4 5.5 s on): a loose sagging loop round the bird (the otter's hand-over)
    gathers up, tightens to the body and the ends cross and drop.  t: seconds (breath, swing).
    -> list of ('front' | 'back', fn) layers relative to the torso, and the ends' anchors (screen px)"""
    Rb, bc = geo['Rb'], geo['bc']
    k = V.k
    wpx, Lpx = _scarf_size(V, Hs)
    view_dir = V.M.T @ np.array([0, 0, 1.0])
    e = float(np.clip(w_wrap, 0, 1)); e = e * e * (3 - 2 * e)
    rs = 1 + .10 * P['puff']
    breath = 1 + .018 * math.sin(2 * math.pi * t / 1.7 + .6)
    s = np.linspace(0, 1, 48)
    ext = -.35 + .78 * e                         # how far each half reaches past the front (crossed when > 0)
    # snug (round 2): high round the base of the neck at the back, forward over the shoulders, then down to cross on
    # the upper breast -- a shawl round the neck and shoulders, not a belt round the middle
    y1 = 19.0 - 3.0 * s - 11.0 * s ** 4
    y0 = 6.0 - 6.0 * s - 12.0 * s * s - 4.0 * np.sin(np.pi * s)   # loose: the hand-over's loop sagging low in front
    yy = y0 * (1 - e) + y1 * e
    grow = (1 + .38 * (1 - e)) * breath
    c_ = np.sqrt(np.clip(1 - (np.clip(yy, -18, 18) / 19.5) ** 2, .2, 1))
    ax = (25.5 * c_ * rs + 2.0) * grow
    az = (17.5 * c_ * rs + 4.2) * grow
    near = 1 if V.d(Rb @ [0, 0, 1.0])[2] > 0 else -1
    wind3 = _wind3(wind)
    halves = []
    for h in (-near, near):                      # the far half first, the near one crosses over it
        ph = np.pi - h * (np.pi + ext) * s
        cx = 1.5 + 7.0 * np.clip(yy / 19.0, 0, 1) * e          # the neck rises forward of the body's centre
        loc = np.stack([cx + ax * np.cos(ph), yy, az * np.sin(ph)], 1)
        nl = np.stack([np.cos(ph) / ax, np.zeros_like(ph), np.sin(ph) / az], 1)
        p3 = bc[None] + loc @ Rb.T
        nrm = nl @ Rb.T
        # the band is a little proud of the body: cut it where it is already inside the silhouette, so it goes round
        vis = (nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)) @ view_dir > .2
        halves.append((h, p3, vis))
    used = sum(_arclen(p3) for _, p3, _ in halves) * k     # px of band laid round the bird
    spare = max(Lpx - used, 10.0 * k)
    out, anchors = [], []
    for j, (h, p3, vis) in enumerate(halves):
        p2 = V.p(p3)[:, :2]
        # what is not laid round the bird hangs, the rest of a long end tucked into the wrap
        Lend = min(spare * (.56 if h == near else .44), STAND_U * k * (.44 if h == near else .34))
        # the free end: off the crossing, heading down and a little outward, a chain that hangs and swings
        tg = p2[-1] - p2[-4]; tg = tg / (np.hypot(*tg) + 1e-9)
        d0 = tg * .55 + np.array([0.0, 1.0])
        hang = SC.held(p2[-1], d0, Lend, wpx, t, wind=wind3, droop=.85, flutter=.35, n=12, seed=seed * 3 + 7 + j)
        runs = _runs(vis)
        tw_ = lambda u, j=j: .14 * math.sin(u * 4.0 + 1.3 * j + .5) + .06
        for ru in runs:
            if len(ru) < 3: continue
            if ru[-1] == len(s) - 1:
                cl = np.vstack([p2[ru], hang[1:]])
                fn = SC.band_fn(cl, wpx, env, seed=seed * 5 + 11 * j + 3, twist=tw_, fringe=(False, True), t=t, wind=wind3)
            else:
                fn = SC.band_fn(p2[ru], wpx, env, seed=seed * 5 + 11 * j + 1, twist=tw_, fringe=(False, False))
            out.append(('front', fn))
        if not vis[-1]:
            # turned away from us: the end hangs on the far side of the body, seen below and past it
            fn = SC.band_fn(hang, wpx, env, seed=seed * 5 + 11 * j + 5, fringe=(False, True), t=t, wind=wind3)
            out.append(('back', fn))
        anchors.append(p2[-1])
    # where the halves cross on the breast the band gathers into a soft tuck (once it is snug)
    h, p3, vis = halves[-1]
    ic = int(np.argmin(np.abs(np.pi - (np.pi + ext) * s)))
    if e > .4 and vis[ic]:
        g = (e - .4) / .6
        out.append(('front', SC.bunch_fn(V.p(p3[ic])[:2] + [0.0, .1 * wpx], wpx * .52 * g, wpx * .44 * g, env,
                                         seed=seed + 17, rot=-.5 * near, folds=2)))
    return out, anchors


def scarf_loose_layers(P, V, geo, env, wind=None, t=0.0, reach=None, slack=0.0, Hs=None, seed=0):
    """the scarf hanging loosely round the neck: twice round, knotted loosely on the breast, the two ends hanging
    down the front and taken by the wind (world.WIND, plus the gust's strength folded in by the caller).
    reach: (screen x, y, amount) the long end is pulled out to (s13: the otter's paw closing on it).
    slack 0..1: the knot worked loose in a hard wind, so more of the long end is out and streaming.
    -> list of ('front' | 'back', fn) layers relative to the torso, and the knot (screen px)"""
    Rb, hd = geo['Rb'], geo['hd']
    k = V.k
    wpx, Lpx = _scarf_size(V, Hs)
    view_dir = V.M.T @ np.array([0, 0, 1.0])
    nc = geo['neck'] * .45 + (hd + Rb @ [-2.0, -10.0, 0]) * .55
    ax = unit(hd - geo['neck'])
    e1 = unit(np.cross(ax, [0, 0, 1.0])) if abs(ax[2]) < .9 else np.array([1.0, 0, 0])
    e2 = np.cross(ax, e1)
    wind3 = _wind3(wind)
    out = []
    th = np.linspace(-np.pi, np.pi, 61)
    used = 0.0
    loops = []
    for li, (dn, rr, dz) in enumerate(((-3.2, 12.6, .0), (0.0, 11.2, 1.2))):
        c0 = nc + ax * dn
        # the lower turn sits on the breast, the upper one round the throat; each sags a little at the front
        ring = c0[None] + np.outer(rr * np.cos(th), e1) + np.outer(rr * np.sin(th), e2) \
            - ax[None] * ((1.8 + 1.2 * li) * np.maximum(np.cos(th), 0) ** 2)[:, None]
        vis = ((ring - c0) / rr) @ view_dir > -.15
        used += 2 * np.pi * rr * k
        loops.append((ring, vis))
    # the knot, on the front of the lower turn, a little to the bird's right
    kn = nc - ax * 3.2 + e1 * 12.0 + e2 * 2.0 + Rb @ [0, -2.0, 0]
    kn_front = (unit(kn - nc) @ view_dir) > -.2
    ks = V.p(kn)[:2]
    for li, (ring, vis) in enumerate(loops):
        idx = np.where(vis)[0]
        if not len(idx): continue
        if vis[0] and vis[-1] and not vis.all():
            jn = np.where(~vis)[0]; idx = np.r_[np.arange(jn[-1] + 1, len(th) - 1), np.arange(0, jn[0])]
        arc = V.p(ring[idx])[:, :2]
        if len(arc) < 3: continue
        out.append(('front', SC.band_fn(arc, wpx * (.86 if li else .92), env, seed=seed * 7 + 2 * li + 1,
                                        twist=lambda u, li=li: .3 * math.sin(u * 6.0 + 2.1 * li) + .1, fringe=(False, False))))
    spare = max(Lpx - used, 16.0 * k)
    ends = []
    for j, (frac, dx_, ph) in enumerate(((.58, .35, 0.0), (.42, -.25, 1.7))):
        Le = spare * frac
        if j == 0: Le *= 1 + 1.1 * slack
        d0 = np.array([dx_ + 1.4 * wind3[0] * wind3[2], 1.0])      # they leave the knot already leaning downwind
        # soft knitted ends: a slow wave down them even in still air, a quick flutter in the wind
        flt = .7 + .9 * wind3[2]
        # (round 2) a soft end streams out downwind in the afternoon breeze (s10 0.45) rather than hanging
        pts = SC.held(ks, d0, Le, wpx, t, wind=wind3, droop=max(.2, .95 - 1.3 * wind3[2]), flutter=flt, n=16,
                      seed=seed * 11 + 5 + j, lift=.6 * slack + .25 * wind3[2])
        if reach is not None and j == 0 and reach[2] > 0:
            # the long end pulled out toward the otter's paw: a shallow sag between the knot and the paw
            a_ = float(np.clip(reach[2], 0, 1))
            tgt = np.array(reach[:2], float)
            U_ = SC.slung(ks, tgt, max(Le, np.hypot(*(tgt - ks)) * 1.04), wpx, sag=.5, t=t, wind=wind3, n=len(pts), seed=5)
            pts = pts * (1 - a_) + U_ * a_
        ends.append(pts)
        out.append(('front' if kn_front else 'back',
                    SC.band_fn(pts, wpx * .95, env, seed=seed * 7 + 9 + j, fringe=(False, True), t=t, wind=wind3,
                               twist=lambda u, j=j: .45 * math.sin(u * 5.0 + 1.9 * j + t * 3.0) + .15)))
    # the knot itself: a small soft wad over the roots of the ends
    out.append(('front' if kn_front else 'back', SC.bunch_fn(ks, wpx * .55, wpx * .48, env, seed=seed + 3, rot=.4, folds=2)))
    return out, ks, ends


# ------------------------------------------------------------------ draw
def draw(img, view, P, env, seed=0, lw=None, scarf=None, extra=None, adult=False, clip=None, detail=None, ret_layer=False):
    """composite the gull into img.  scarf: None | ('wrap', t_wrap, t, wind, Hs) | ('loose', wind, t, reach, slack, Hs)
    (wind: world.WIND-style screen (dx, dy, strength); Hs: the otter's standing height px in the shot).
    extra: [(zkey or 'front' or 'back', fn(cel))].  Returns dict of screen points."""
    V = view; k = V.k
    if lw is None: lw = float(np.clip(1.3 + k * .3, 1.0, 3.2))
    if detail is None: detail = k > .7
    pieces, geo = build(P, V, adult)
    for q in pieces:
        for pr in q.prims: pr.bake(V)
        q.zkey = float(np.mean([pr.zc for pr in q.prims]))
    byn = {q.name: q for q in pieces}
    byn['head'].zkey += 2.0 * k
    byn['beak'].zkey = byn['head'].zkey + (1.0 * k if V.d(geo['Rh'] @ [1, 0, 0])[2] > -.3 else -30 * k)
    byn['jaw'].zkey = byn['beak'].zkey - .3
    byn['tail'].zkey -= 4 * k
    for nm in ('legL', 'legR'):
        if nm in byn and P['tuck'] > .3: byn[nm].zkey = byn['torso'].zkey - 1.0
    sc_layers, zs, out_sc = [], None, {}
    if scarf is not None:
        a_ = lambda i, dflt=None: scarf[i] if len(scarf) > i else dflt
        if scarf[0] == 'wrap':
            sc_layers, anc = scarf_wrap_layers(P, V, geo, env, scarf[1], a_(2, 0.0), a_(3), a_(4), seed)
            out_sc = dict(scarfA=anc[0], scarfB=anc[1])
        else:
            sc_layers, ks, _ = scarf_loose_layers(P, V, geo, env, scarf[1], a_(2, 0.0), a_(3), a_(4, 0.0), a_(5), seed)
            out_sc = dict(knot=ks)
        zs = byn['torso'].zkey + 1.0
        byn['head'].zkey = max(byn['head'].zkey, zs + .5)
        if scarf[0] == 'wrap':
            for nm in ('legL', 'legR'):
                if nm in byn: byn[nm].zkey = zs - .7
    layers = [(q.zkey, 'piece', q) for q in pieces]
    wings = {}
    for s_ in 'LR':
        wg = wing_geo(P, s_, geo['Rb'], geo['bc'])
        fn, z = wing_layer(V, wg, env, k, lw, seed, adult, detail)
        # a folded wing lies on the flank: in front of the torso on its own side, behind it on the far side
        side_z = V.d(geo['Rb'] @ [0, 0, 1.0 if s_ == 'R' else -1.0])[2]
        if wg['spread'] < .35:
            z = byn['torso'].zkey + (.8 if side_z > 0 else -.8) * (10 * k if side_z > 0 else 10 * k)
        if zs is not None and scarf[0] == 'wrap' and wg['spread'] < .35 and side_z > 0:
            z = zs - .5                           # the wrapped scarf holds the folded wing in
        layers.append((z, 'wing', fn)); wings[s_] = wg
    mf = mouth_layer(V, geo, P, env, k, lw)
    if mf is not None: layers.append((byn['jaw'].zkey - .1, 'extra', mf))
    sf = snow_layer(V, geo, P, env, k, lw, seed)
    if sf is not None: layers.append((byn['torso'].zkey + 10.5 * k, 'extra', sf))
    hz = byn['head'].zkey
    layers.append((hz + .5, 'face', None))
    for i, (where, fn) in enumerate(sc_layers):
        layers.append(((zs + .01 * i) if where == 'front' else (byn['torso'].zkey - 1.5 + .01 * i), 'extra', fn))
    if extra:
        for zk, fn in extra:
            if zk == 'front': zk = 1e9
            elif zk == 'back': zk = -1e9
            layers.append((zk, 'extra', fn))
    layers.sort(key=lambda t: t[0])
    pts_all = [pr.bb for q in pieces for pr in q.prims]
    wp = np.vstack([V.p(np.vstack([fd['poly'] for fd in wg['feathers']]))[:, :2] for wg in wings.values()])
    m = 10 * k + 12
    X0 = int(min(min(b[0] for b in pts_all), wp[:, 0].min()) - m); Y0 = int(min(min(b[1] for b in pts_all), wp[:, 1].min()) - m)
    X1 = int(max(max(b[2] for b in pts_all), wp[:, 0].max()) + m); Y1 = int(max(max(b[3] for b in pts_all), wp[:, 1].max()) + m)
    for _, fn in sc_layers:
        bb = getattr(fn, 'bb', None)
        if bb is None: continue
        X0, Y0, X1, Y1 = min(X0, int(bb[0])), min(Y0, int(bb[1])), max(X1, int(bb[2]) + 1), max(Y1, int(bb[3]) + 1)
    Hh, Ww = img.shape[:2]
    X0, Y0 = max(X0, -200), max(Y0, -200); X1, Y1 = min(X1, Ww + 200), min(Y1, Hh + 200)
    out = dict(out_sc)
    if X1 <= X0 + 2 or Y1 <= Y0 + 2:
        return _points(out, V, P, geo, wings)
    buf = np.zeros((Y1 - Y0, X1 - X0, 4), f32)
    info_head = None
    for zk, kind, obj in layers:
        if kind == 'piece':
            r = render_piece(obj, V, env, seed, clip)
            if r is None: continue
            rgba, ox, oy, info = r
            if obj.name == 'head': info_head = info
            cel = Cel(info['w'] + 8, info['h'] + 8, ox - 4, oy - 4)
            lwp = lw * (1.0 if k > .5 else .8)
            ink_piece(cel, obj, info, env, k, seed, lwp)
            ln = cel.rgba()
            if clip is not None: ln *= clip(ox - 4, oy - 4, info['w'] + 8, info['h'] + 8)[..., None]
            over_into(buf, X0, Y0, rgba, ox, oy)
            over_into(buf, X0, Y0, ln, ox - 4, oy - 4)
        else:
            cel = Cel(X1 - X0, Y1 - Y0, X0, Y0)
            if kind == 'face':
                if info_head is None: continue
                for s in (-1, 1):
                    e = draw_eye(cel, V, geo, P, env, s, k, lw, adult)
                    if e: out['eye' + ('L' if s < 0 else 'R')] = e['c']
            else:
                obj(cel)
            ln = cel.rgba()
            if clip is not None: ln *= clip(X0, Y0, X1 - X0, Y1 - Y0)[..., None]
            over_into(buf, X0, Y0, ln, X0, Y0)
    if ret_layer:
        return buf, X0, Y0, _points(out, V, P, geo, wings)
    x0, y0 = max(0, X0), max(0, Y0); x1, y1 = min(Ww, X1), min(Hh, Y1)
    if x1 > x0 and y1 > y0:
        s = buf[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - s[..., 3:4]) + s[..., :3]
    return _points(out, V, P, geo, wings)


def _points(out, V, P, geo, wings):
    H, B = geo['H'], geo['B']
    fl, fr = np.array(P['footL'], float), np.array(P['footR'], float)
    out.update(beak=V.p(H([25.5, -4.2, 0]))[:2], head=V.p(geo['hd'])[:2], crown=V.p(H([0, 13.5, 0]))[:2],
               body=V.p(geo['bc'])[:2], seat=V.p(B([-2.0, -18.0, 0]))[:2], feet=V.p((fl + fr) / 2)[:2],
               footL=V.p(fl)[:2], footR=V.p(fr)[:2], neck=V.p(geo['neck'])[:2],
               tipL=V.p(wings['L']['tipP'])[:2], tipR=V.p(wings['R']['tipP'])[:2])
    return out


def silhouette(img, view, P, col, alpha=1.0, adult=True, seed=0, rim=None):
    """the whole bird as one flat shape (s19's glimpse in the beam): drawn as a cel, filled in one colour.
    rim=(colour, px, strength): a thin glow round the edge (the beam's haze catching the feathers), so the shape
    still reads where it crosses dark sky"""
    env = GEnv(dict(dir=(0, -1), color='#ffffff', amt=0.0), adult=adult, rim=0.0, rim2=0.0, line=col)
    for nm in list(env.pal):
        env.pal[nm] = col if isinstance(col, str) else '#%02x%02x%02x' % tuple(int(255 * c) for c in col)
    env._cache = {}
    buf, X0, Y0, pts = draw(img, view, P, env, seed=seed, adult=adult, detail=False, ret_layer=True)
    Hh, Ww = img.shape[:2]
    x0, y0 = max(0, X0), max(0, Y0); x1, y1 = min(Ww, X0 + buf.shape[1]), min(Hh, Y0 + buf.shape[0])
    if x1 > x0 and y1 > y0:
        a = buf[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0, 3:4] * alpha
        c = rgb(col) if isinstance(col, str) else np.asarray(col, f32)
        if rim is not None:
            rc, rp, rs = rim
            r = max(1, int(round(rp)))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            a0 = np.ascontiguousarray(buf[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0, 3], dtype=np.float32)
            ring = np.clip(cv2.GaussianBlur(cv2.dilate(a0, ker), (0, 0), r * .6) - a0, 0, 1)[..., None] * rs * alpha
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - ring) + rgb(rc)[None, None] * ring
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + c[None, None] * a
    return pts


# ------------------------------------------------------------------ geometry without drawing (acting uses these)
def head_rot(P):
    return _bframe(P) @ rot((0, 1, 0), P['hyaw']) @ rot((0, 0, 1), P['hpitch']) @ rot((1, 0, 0), P['hroll'])


def beak_body(P):
    """the beak tip in body space"""
    return np.array(P['head'], float) + head_rot(P) @ np.array([25.5, -4.2, 0])


def crown_body(P):
    return np.array(P['head'], float) + head_rot(P) @ np.array([0, 13.5, 0])


def seat_body(P):
    return np.array(P['body'], float) + _bframe(P) @ np.array([-2.0, -18.0, 0])


def feet_body(P):
    return (np.array(P['footL'], float) + np.array(P['footR'], float)) / 2


def view_at(pt_body, tx, ty, k, yaw=0.0, tilt=.08, roll=0.0):
    """a View whose body point pt_body lands on screen (tx, ty)"""
    V0 = View(0, 0, k, yaw=yaw, tilt=tilt, roll=roll)
    p = V0.p(pt_body)
    return View(tx - p[0], ty - p[1], k, yaw=yaw, tilt=tilt, roll=roll)


def reach_head(P, V, pt_body, target, maxd=16.0):
    """move the head (the neck stretches) so that body point pt_body(P) lands on screen target; returns new pose"""
    cur = V.p(pt_body(P))[:2]
    d = (np.asarray(target, float) - cur) / V.k
    A = V.M[:2, :2]                      # screen from body f, u
    try:
        dq = np.linalg.solve(A, d)
    except np.linalg.LinAlgError:
        dq = np.linalg.lstsq(V.M[:2], d, rcond=None)[0][:2]
    n = np.hypot(*dq)
    if n > maxd: dq = dq * maxd / n
    Q = dict(P); h = np.array(P['head'], float); h[:2] += dq; Q['head'] = tuple(h)
    return Q
