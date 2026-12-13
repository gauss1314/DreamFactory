"""The Red Scarf: listening aids for the sound lane. Not part of the film; nothing imports it.

  .venv/bin/python films/red-scarf/sound_qa.py build  <out>           # like `film.py sound`, and keeps the pre-limiter bus
  .venv/bin/python films/red-scarf/sound_qa.py listen <out> <qa dir>  # spectrograms, loudness, cue-sync, clicks, clipping

`listen` judges the way the pipeline does: cue-sync (pipeline/checks/media.mjs: the stem's band energy in 2 ms hops, the
steepest 10 ms rise within 0.12 s of the event must be >= 6 dB and within 60 ms of it) and audio-levels (-14 +-2.5 LUFS,
true peak <= -1 dBFS). It adds what an ear would catch: per-shot loudness, limiter work, clicks at cuts, clipped samples.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ENGINE = os.path.join(ROOT, 'verticals', 'anime')
for p in (os.path.join(ENGINE, 'audio'), os.path.join(ENGINE, 'world'), ENGINE, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
SR = 48000


# ------------------------------------------------------------------ build with the bus kept
def build(out):
    sys.path.insert(0, os.path.join(ENGINE, 'tools'))
    import argparse
    import sound_bus
    import film as driver
    keep = {}
    fin = sound_bus.finish

    def finish(bus, log=print, **kw):
        keep['bus'] = {k: v.astype(np.float32) for k, v in bus.items()}
        r = fin(bus, log, **kw)
        keep['out'] = r
        return r
    sound_bus.finish = finish
    driver.cmd_sound(argparse.Namespace(film=HERE, out=out))
    np.savez(os.path.join(out, 'bus.npz'), music=keep['bus']['music'], sfx=keep['bus']['sfx'])


# ------------------------------------------------------------------ listening
def shots_and_events():
    with open(os.path.join(HERE, 'film.json'), encoding='utf8') as fh:
        film = json.load(fh)
    t = 0.0
    shots, events = [], []
    for sc in film['scenes']:
        shots.append((sc['id'], t, t + sc['duration']))
        for name, at in (sc.get('events') or {}).items():
            many = isinstance(at, list)
            for k, x in enumerate(at if many else [at]):
                events.append((f"{sc['id']}.{name}" + (f'.{k + 1}' if many else ''), t + x))
        t += sc['duration']
    return shots, sorted(events, key=lambda e: e[1]), t


def read(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype='float64', always_2d=True)
    assert sr == SR
    return x.T


def cue_rise(x, t, band):
    """The pipeline's cue-sync for one event: (offset seconds or None, rise dB, env, t0)."""
    from scipy import signal
    a = max(0, int(round((t - .5) * SR)))
    seg = x[a:a + SR]
    lo, hi = band
    c = np.sqrt(lo * hi)
    q = c / (hi - lo)
    w = 2 * np.pi * c / SR
    al = np.sin(w) / (2 * q)
    a0 = 1 + al
    y = signal.lfilter([al / a0, 0, -al / a0], [1, -2 * np.cos(w) / a0, (1 - al) / a0], seg)
    hop = int(round(.002 * SR))
    m = len(y) // hop
    env = 10 * np.log10((y[:m * hop].reshape(m, hop) ** 2).mean(1) + 1e-12)
    t0 = t - a / SR
    best, rise = None, 0.0
    for i in range(5, m):
        tt = i * hop / SR
        if abs(tt - t0) > .12:
            continue
        r = env[i] - env[i - 5]
        if r > rise:
            rise, best = r, tt
    return (None if best is None or rise < 6 else best - t0), rise, env, t0


def momentary(x, win=.4, hop=.05):
    import core
    y = core.k_weight(x)
    p = (y ** 2).sum(0)
    cs = np.concatenate([[0], np.cumsum(p)])
    w, h = int(win * SR), int(hop * SR)
    i = np.arange(0, len(p) - w + 1, h)
    return (i + w / 2) / SR, -0.691 + 10 * np.log10(np.maximum((cs[i + w] - cs[i]) / w, 1e-12))


def clicks(x, label, marks=(), top=8):
    """Single-sample steps: the 2nd difference of the signal high-passed at 6 kHz against its local level.
    Returns the worst places [(t, ratio, abs)] and the ratio at each mark (cuts, epoch edges)."""
    from scipy import signal
    sos = signal.butter(4, 6000, 'highpass', fs=SR, output='sos')
    h = signal.sosfilt(sos, x)
    d = np.abs(np.diff(h, 2))
    blk = int(.001 * SR)
    m = len(d) // blk
    pk = d[:m * blk].reshape(m, blk).max(1)
    rms = np.sqrt((d[:m * blk].reshape(m, blk) ** 2).mean(1))
    # the neighbourhood: median rms over 41 ms around each millisecond
    from scipy.ndimage import median_filter
    nb = median_filter(rms, 41, mode='nearest')
    ratio = pk / (nb * 4 + 2e-5)
    worst = np.argsort(ratio)[::-1]
    picked = []
    for i in worst:
        if all(abs(i - j) > 30 for j, _, _ in picked):
            picked.append((i, ratio[i], pk[i]))
        if len(picked) >= top:
            break
    at = [(t, float(ratio[max(0, int(t * 1000) - 3):int(t * 1000) + 4].max())) for t in marks]
    return [(i / 1000, r, a) for i, r, a in picked], at


def spectrogram(x, t0, t1, fmin=40, fmax=16000, rows=220, pps=80):
    """log-frequency magnitude spectrogram (dB) of x[t0:t1], pps columns per second"""
    n = 2048
    hop = int(round(SR / pps))
    a = int(t0 * SR)
    b = int(t1 * SR)
    seg = np.concatenate([np.zeros(n // 2), x[a:b], np.zeros(n)])
    cols = int(round((t1 - t0) * pps))
    win = np.hanning(n)
    idx = np.arange(cols)[:, None] * hop + np.arange(n)[None]
    S = np.abs(np.fft.rfft(seg[idx] * win, axis=1)) / (n / 4)
    f = np.fft.rfftfreq(n, 1 / SR)
    fr = np.geomspace(fmin, fmax, rows)
    # average the bins that fall in each row (interpolate where a row is narrower than a bin)
    edges = np.sqrt(fr[:-1] * fr[1:])
    edges = np.concatenate([[fmin / 1.02], edges, [fmax * 1.02]])
    P = S ** 2
    cs = np.concatenate([np.zeros((cols, 1)), np.cumsum(P, 1)], 1)
    i0 = np.searchsorted(f, edges[:-1])
    i1 = np.maximum(np.searchsorted(f, edges[1:]), i0 + 1)
    out = (cs[:, i1] - cs[:, i0]) / (i1 - i0)
    return 10 * np.log10(out.T[::-1] + 1e-14)


def put(img, s, xy, col=(255, 255, 255), sc=.5, th=1):
    import cv2
    cv2.putText(img, s, (int(xy[0]), int(xy[1])), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, (int(xy[0]), int(xy[1])), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)


def panel(x, t0, t1, label, pps=80, rows=200, lo=-90, hi=-10):
    import cv2
    S = spectrogram(x, t0, t1, rows=rows, pps=pps)
    u = np.clip((S - lo) / (hi - lo), 0, 1)
    img = cv2.applyColorMap((u * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    for f in (100, 1000, 10000):
        y = int((1 - np.log(f / 40) / np.log(16000 / 40)) * rows)
        cv2.line(img, (0, y), (12, y), (200, 200, 200), 1)
        put(img, f'{f // 1000}k' if f >= 1000 else str(f), (14, y + 4), sc=.35)
    put(img, label, (40, 14), sc=.45)
    return img


def strip(curves, t0, t1, w, h=120, lo=-50, hi=-5, marks=()):
    """loudness curves [(t, L, colour, name)] on one strip, with grid lines every 5 LU"""
    import cv2
    img = np.full((h, w, 3), 24, np.uint8)
    for L in range(int(lo), int(hi) + 1, 5):
        y = int((hi - L) / (hi - lo) * h)
        cv2.line(img, (0, y), (w, y), (60, 60, 60) if L % 10 else (90, 90, 90), 1)
        if L % 10 == 0:
            put(img, str(L), (2, y - 2), sc=.33)
    for t, L, col, name in curves:
        k = (t >= t0) & (t <= t1)
        xs = ((t[k] - t0) / (t1 - t0) * w).astype(int)
        ys = ((hi - np.clip(L[k], lo, hi)) / (hi - lo) * h).astype(int)
        cv2.polylines(img, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
    return img


def listen(out, qa):
    import cv2
    import core
    cv2.setNumThreads(2)
    os.makedirs(qa, exist_ok=True)
    shots, events, dur = shots_and_events()
    mus = read(os.path.join(out, 'audio', 'music.wav'))[0]
    sfx = read(os.path.join(out, 'audio', 'sfx.wav'))[0]
    mst = read(os.path.join(out, 'audio', 'master.wav'))
    with open(os.path.join(out, 'build', 'cues.json')) as fh:
        cues = {c['name']: c for c in json.load(fh)}
    rep = []
    P = lambda s='': (rep.append(s), print(s))
    I, stmax, _ = core.loudness(mst)
    tp = core.true_peak(mst)
    mono = (mus + sfx)[None]
    Im = core.loudness(mono)[0]
    P(f'master: {I:.1f} LUFS, short-term max {stmax:.1f}, true peak {tp:.1f} dBTP, LRA {core.lra(mst):.1f} LU')
    # the check's own mix: mono music + sfx brought to -14 (the pipeline's limiter then catches what is over -2.5 dBFS)
    g = 10 ** ((-14 - Im) / 20)
    pk = 20 * np.log10(np.abs(mono[0] * g).max() + 1e-12)
    over = np.flatnonzero(np.abs(mono[0] * g) > 10 ** (-2.5 / 20))
    P(f'check mix (mono stems): {Im:.1f} LUFS; at -14 its sample peak would be {pk:.1f} dBFS; '
      f'{len(over)} samples over the pipeline limiter (-2.5 dBFS){" at " + str(sorted(set(np.round(over / SR, 1)))[:12]) if len(over) else ""}')
    for nm, x in (('music', mus), ('sfx', sfx)):
        P(f'{nm}.wav: {np.sum(np.abs(x) >= 32767 / 32768)} clipped samples, peak {20 * np.log10(np.abs(x).max() + 1e-12):.1f} dBFS')
    P(f'master.wav: {np.sum(np.abs(mst) >= 32767 / 32768)} clipped samples')
    bus = None
    if os.path.exists(os.path.join(out, 'bus.npz')):
        z = np.load(os.path.join(out, 'bus.npz'))
        bus = {k: z[k].astype(np.float64) for k in ('music', 'sfx')}
        mix = bus['music'] + bus['sfx']
        gb = 10 ** ((-14 - core.loudness(mix)[0]) / 20)
        lg = core.limiter_gain(mix * gb, -2.6, look=.006, rel=.25)
        red = -20 * np.log10(lg)
        P(f'limiter (finish, -2.6 dBTP ceiling): max {red.max():.1f} dB; time over 1 dB {np.mean(red > 1) * dur:.2f} s, over 3 dB {np.mean(red > 3) * dur:.2f} s')
        hot = np.flatnonzero(red > 1.0)
        if len(hot):
            spans = []
            s0 = hot[0]
            for a, b in zip(hot[:-1], hot[1:]):
                if b - a > SR // 20:
                    spans.append((s0, a))
                    s0 = b
            spans.append((s0, hot[-1]))
            P('  limiting > 1 dB: ' + ', '.join(f'{a / SR:.2f}-{b / SR:.2f}s ({red[a:b + 1].max():.1f} dB, '
                                                  f'{"music" if np.abs(bus["music"][:, a:b + 1]).max() > np.abs(bus["sfx"][:, a:b + 1]).max() else "sfx"})'
                                                  for a, b in spans))
    # per shot
    P('')
    P('shot   start  len   all LUFS  music  sfx   max-momentary  (momentary 400 ms, K-weighted, at the master level)')
    gm = 10 ** ((I - Im) / 20)
    tm, Lm = momentary(mus[None] * gm)
    ts, Ls = momentary(sfx[None] * gm)
    ta, La = momentary(mst)
    for sid, a, b in shots:
        def li(x):
            seg = x[:, int(a * SR):int(b * SR)]
            return core.loudness(seg)[0] if seg.shape[1] > SR else -99
        k = (ta >= a) & (ta < b)
        P(f'{sid:5s} {a:6.1f} {b - a:5.1f}   {li(mst):6.1f}  {li(mus[None] * gm):6.1f} {li(sfx[None] * gm):6.1f}   {La[k].max():6.1f}')
    # cue-sync
    P('')
    P('cue-sync (pipeline rule: rise >= 6 dB within +-0.12 s, onset within 60 ms)')
    stems = dict(music=mus, sfx=sfx)
    fails = 0
    zoom = []
    for name, t in events:
        c = cues.get(name)
        if not c:
            P(f'  {name:12s} {t:7.2f}  NO CUE')
            fails += 1
            continue
        off, rise, env, t0 = cue_rise(stems[c['stem']], t, c['band'])
        ok = off is not None and abs(off) <= .06
        fails += not ok
        P(f'  {name:12s} {t:7.2f}  {c["stem"]:5s} {c["band"]}  rise {rise:5.1f} dB  '
          f'{"off %+4d ms" % round(off * 1000) if off is not None else "no onset"}  {"ok" if ok else "FAIL"}')
        zoom.append((name, t, c, env, t0, off, rise, ok))
    P(f'  {len(events) - fails}/{len(events)} pass')
    # clicks
    P('')
    edges = sorted(set([a for _, a, _ in shots[1:]]))
    for nm, x in (('music', mus), ('sfx', sfx), ('master', mst.mean(0))):
        worst, at = clicks(x, nm, edges)
        P(f'clicks {nm}: worst ' + ', '.join(f'{t:.3f}s x{r:.1f}' for t, r, _ in worst[:6]))
        bad = [(t, r) for t, r in at if r > 3]
        P(f'  at cuts: max x{max(r for _, r in at):.1f}' + (f'; over x3 at {[(round(t, 2), round(r, 1)) for t, r in bad]}' if bad else ''))
    with open(os.path.join(qa, 'report.txt'), 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    # pictures: three sheets of 50 s, two rows of 25 s each
    W = 2000
    for q in range(3):
        rowsimg = []
        for r in range(2):
            t0 = q * 50 + r * 25
            t1 = min(dur, t0 + 25)
            pps = W / 25
            pm = panel(mus * gm, t0, t1, f'music {t0:.0f}-{t1:.0f}s', pps=pps)
            px = panel(sfx * gm, t0, t1, 'sfx', pps=pps)
            st = strip([(tm, Lm, (255, 160, 80), 'music'), (ts, Ls, (80, 200, 255), 'sfx'), (ta, La, (240, 240, 240), 'all')], t0, t1, pm.shape[1])
            if bus is not None:
                xs = np.arange(int(t0 * SR), int(t1 * SR), SR // 200)
                rd = red[xs]
                yy = (np.clip(rd, 0, 10) / 10 * 60).astype(int)
                xx = ((xs / SR - t0) / (t1 - t0) * st.shape[1]).astype(int)
                for x_, y_ in zip(xx, yy):
                    if y_ > 0:
                        cv2.line(st, (x_, 0), (x_, y_), (60, 60, 255), 1)
            img = np.concatenate([pm, px, st], 0)
            Hh = img.shape[0]
            for sid, a, b in shots:
                if t0 <= a <= t1:
                    x_ = int((a - t0) * pps)
                    cv2.line(img, (x_, 0), (x_, Hh), (255, 255, 255), 2)
                if a < t1 and b > t0:
                    put(img, sid, (max(0, (a - t0) * pps) + 6, Hh - 8), sc=.6, th=2)
            for k, (name, t) in enumerate(events):
                if t0 <= t <= t1:
                    x_ = int((t - t0) * pps)
                    c = cues.get(name, {}).get('stem', 'sfx')
                    y0 = 0 if c == 'music' else pm.shape[0]
                    cv2.line(img, (x_, y0), (x_, y0 + pm.shape[0]), (0, 255, 0), 1)
                    put(img, name.split('.', 1)[1], (x_ + 3, y0 + 30 + 14 * (k % 3)), (120, 255, 120), sc=.4)
            rowsimg.append(img)
            rowsimg.append(np.full((10, W, 3), 0, np.uint8))
        cv2.imwrite(os.path.join(qa, f'spec_{q + 1}.jpg'), np.concatenate(rowsimg, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # the events up close: one tile per event, its stem's spectrogram over +-0.5 s and the cue-sync band envelope
    tiles = []
    for name, t, c, env, t0, off, rise, ok in zoom:
        x = stems[c['stem']] * gm
        sp = panel(x, t - .5, t + .5, f'{name} {c["stem"]}', pps=300, rows=140)
        w = sp.shape[1]
        st = np.full((90, w, 3), 24, np.uint8)
        e = np.clip((env - env.max() + 60) / 60, 0, 1)
        xs = (np.arange(len(env)) * .002 / 1.0 * w).astype(int)
        ys = (90 - e * 86).astype(int)
        cv2.polylines(st, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, (80, 200, 255), 1, cv2.LINE_AA)
        img = np.concatenate([sp, st], 0)
        xe = int(t0 / 1.0 * w)
        cv2.line(img, (xe, 0), (xe, img.shape[0]), (0, 255, 0), 1)
        lo_, hi_ = c['band']
        for f in (lo_, hi_):
            y = int((1 - np.log(f / 40) / np.log(16000 / 40)) * 140)
            cv2.line(img, (w - 30, y), (w, y), (0, 255, 0), 1)
        if off is not None:
            xo = int((t0 + off) / 1.0 * w)
            cv2.line(img, (xo, 140), (xo, img.shape[0]), (255, 255, 0), 1)
        put(img, f'{rise:.0f}dB {"%+d ms" % round(off * 1000) if off is not None else "--"}', (4, img.shape[0] - 6), (120, 255, 120) if ok else (80, 80, 255), sc=.45)
        cv2.rectangle(img, (0, 0), (w - 1, img.shape[0] - 1), (90, 90, 90), 1)
        tiles.append(img)
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0)
    cv2.imwrite(os.path.join(qa, 'cues.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build(os.path.abspath(sys.argv[2]))
    else:
        listen(os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]))
