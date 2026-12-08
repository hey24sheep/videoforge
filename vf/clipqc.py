"""Automatic QC + repair for generated (image-to-video) clips. Render python, CPU only (OpenCV + NumPy + SciPy):
~1-2 s per 5 s clip, so it needs no GPU lock and can run while the next clip generates.

    from vf.clipqc import analyze, repair, best_window
    rep = analyze(clip, hints=dict(locked=True, people=False, faces_speaking=False, smoke=False, water=True))
    if rep['fail']: ...retry another seed, or:
    fixed = repair(clip, rep, hints)          # patches 1-3 frame smears, stabilises locked shots (cached mp4)
    s, e = best_window(rep, n_frames)          # cleanest contiguous span of n_frames (trim long clips)

Detectors (all at half resolution unless noted; px values are reported at the clip's native resolution):
  jitter     LK feature tracks + RANSAC similarity per frame pair -> camera path; residual against a 0.6 s
             Savitzky-Golay smooth = high-frequency shake (dock/rail/road wobble).
  transient  pixels that differ from BOTH neighbours (1- or 2-frame pops), L + 2x chroma, blurred, largest
             blob as % of the frame; event when above max(abs floor, k x clip median) so smoke/rain/puddles that
             change every frame raise their own baseline (decoder block smears are isolated spikes).
  sudden     area of large frame-to-frame change, robust z vs the clip (pop-ins, teleports, hard morphs).
  drift      correlation of each frame with frame 0 at 1/8 res (identity / scene drift; reported, not failed).
  mouth      OpenCV YuNet face detector (opencv_zoo face_detection_yunet_2023mar.onnx, MIT licence, 230 KB,
             downloaded once to cache/models/yunet) gives mouth corners + nose; dense flow inside the mouth box
             minus the face's own motion -> lip opening speed. Faces narrower than MIN_FACE px are skipped.
Thresholds live in TH (tuned on early test clips, 576x1024 Wan2.2-TI2V-5B-Turbo, 24 fps).
"""
import os, json, time, subprocess
import numpy as np
import cv2
from .memo import memo, memo_file, tier_dir

VERSION = 'clipqc-1+skipstart'
WORK_W = 288                  # analysis width for portrait clips (long side 512); landscape uses 512
YUNET_URL = ('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/'
             'face_detection_yunet_2023mar.onnx')
MIN_FACE = 60                 # px (native) face width below which mouths are not judged

TH = dict(
    jitter_rms=1.2, jitter_peak=3.0,               # free camera / no hint     (clean clips: 0.2-0.5 / 0.4-1.0)
    jitter_rms_locked=0.7, jitter_peak_locked=2.0,  # structures, static camera (a visibly shaking take: 0.98 / 3.15)
    jitter_rms_people=1.5, jitter_peak_people=3.5,  # close-ups: head motion dominates the tracks (0.5-0.6 / 1.2-1.3)
    jitter_event=1.0,
    trans_floor=1.5, trans_k=3.0,                  # % of frame; x clip median
    trans_floor_busy=2.5, trans_k_busy=4.0,        # smoke / water hints
    trans_fail_pct=3.0, trans_fail_pct_busy=4.5,   # an event this big fails the clip (smaller ones: repair only)
    trans_patch_len=5, trans_patch_area=0.45,      # events up to this long / this much of the frame (bbox) and
    trans_patch_nd=14.0,                           # whose clean neighbours agree (mean |diff| in the bbox, 0-255)
                                                   # are patched by repair()
    sudden_z=12.0, sudden_area=3.0,                # robust z and % area for a sudden-change event
    mouth_speed=0.035, mouth_osc=3, mouth_span_min=8,  # opening speed (fraction of mouth width per frame)
)


def _version():
    """cache version = VERSION + the thresholds, so tuning TH re-checks clips (bump VERSION for code changes)."""
    import hashlib
    return VERSION + ':' + hashlib.blake2b(repr(sorted(TH.items())).encode(), digest_size=6).hexdigest()


# ------------------------------------------------------------------ helpers
def _read(path, full=False):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    small, big = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if full:
            big.append(f)
        h, w = f.shape[:2]
        sw = WORK_W if w < h else 512
        small.append(cv2.resize(f, (sw, int(round(h * sw / w))), interpolation=cv2.INTER_AREA))
    cap.release()
    return small, big, fps


def _norm_hints(h):
    h = dict(h or {})
    out = {k: bool(h.get(k, d)) for k, d in
           (('locked', False), ('people', True), ('faces_speaking', False), ('smoke', False), ('water', False))}
    out['skip_start'] = int(h.get('skip_start', 0))  # frames the edit drops anyway (k6 start pop): never fail on them
    return out


def _groups(idx, gap=1):
    """consecutive frame indices -> [(start, end_inclusive)]"""
    out = []
    for i in idx:
        if out and i - out[-1][1] <= gap + 1:   # up to `gap` missing frames inside one group
            out[-1][1] = i
        else:
            out.append([i, i])
    return [tuple(g) for g in out]


def _camera(G):
    """per-pair similarity (2x3, work-res) via LK + RANSAC; identity when tracking fails."""
    Ms = []
    for i in range(1, len(G)):
        a, b = G[i - 1], G[i]
        M = None
        p0 = cv2.goodFeaturesToTrack(a, 400, 0.01, 5, blockSize=5)
        if p0 is not None and len(p0) > 15:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
            st = st.ravel() == 1
            if st.sum() > 15:
                M, _ = cv2.estimateAffinePartial2D(p0[st], p1[st], method=cv2.RANSAC, ransacReprojThreshold=0.7)
        Ms.append(M if M is not None else np.float64([[1, 0, 0], [0, 1, 0]]))
    return Ms


def _path(Ms, c):
    """cumulative camera path (frame 0 -> frame i) as centre-based (tx, ty, log s, rot): C = T(c+t) L T(-c)."""
    C = np.eye(3)
    par = [(0.0, 0.0, 0.0, 0.0)]
    for M in Ms:
        C = np.vstack([M, [0, 0, 1]]) @ C
        s = np.sqrt(abs(np.linalg.det(C[:2, :2])))
        t = C[:2, :2] @ c + C[:2, 2] - c
        par.append((t[0], t[1], np.log(max(s, 1e-6)), np.arctan2(C[1, 0], C[0, 0])))
    return np.array(par)


def _mat(p, c):
    """centre-based (tx, ty, log s, rot) -> 3x3"""
    tx, ty, ls, rot = p
    s = np.exp(ls)
    L = s * np.float64([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    M = np.eye(3)
    M[:2, :2] = L
    M[:2, 2] = c + np.float64([tx, ty]) - L @ c
    return M


def _smooth(x, win):
    from scipy.signal import savgol_filter
    n = len(x)
    w = min(win, n if n % 2 else n - 1)
    return savgol_filter(x, w, 2, axis=0) if w >= 5 else x.copy()


_YUNET = {}


def _yunet_path():
    d = os.path.join(tier_dir('global'), 'models', 'yunet')
    p = os.path.join(d, 'face_detection_yunet_2023mar.onnx')
    if not os.path.exists(p):
        os.makedirs(d, exist_ok=True)
        import urllib.request
        urllib.request.urlretrieve(YUNET_URL, p + '.tmp')
        os.replace(p + '.tmp', p)
    return p


def _faces(img):
    h, w = img.shape[:2]
    det = _YUNET.get('det')
    if det is None:
        det = _YUNET['det'] = cv2.FaceDetectorYN.create(_yunet_path(), '', (w, h), 0.7, 0.3, 50)
    det.setInputSize((w, h))
    _, f = det.detect(img)
    return f if f is not None else np.zeros((0, 15), np.float32)


# ------------------------------------------------------------------ mouth
def _mouth(small, S, G, fps):
    """Mouth-opening speed per frame for the largest face. Returns dict (per_frame, face_frames, spans)."""
    n = len(small)
    det = {}
    for i in range(0, n, 3):
        f = _faces(small[i])
        if len(f):
            f = f[np.argmax(f[:, 2] * f[:, 3])]
            if f[2] * S >= MIN_FACE:
                det[i] = f
    speed = np.zeros(n)
    if len(det) < max(3, n // 12):
        return dict(checked=True, face_frames=len(det) * 3, per_frame=speed.round(4).tolist(), spans=[],
                    detector='yunet-2023mar')
    keys = np.array(sorted(det))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for i in range(1, n):
        k = keys[np.argmin(np.abs(keys - i))]
        if abs(k - i) > 4:
            continue
        f = det[k]
        x, y, w, h = f[:4]
        nose = f[8:10]
        mr, ml = f[10:12], f[12:14]
        mc = (mr + ml) / 2
        mw = max(np.linalg.norm(ml - mr), 0.3 * w)
        drop = max(mc[1] - nose[1], 0.12 * h)
        x0, x1 = int(mc[0] - 0.8 * mw), int(mc[0] + 0.8 * mw)
        y0, y1 = int(mc[1] - 0.55 * drop), int(mc[1] + 0.75 * drop)
        fx0, fx1, fy0, fy1 = int(x), int(x + w), int(y), int(y + h)
        H, W = G[i].shape
        x0, y0, fx0, fy0 = max(x0, 0), max(y0, 0), max(fx0, 0), max(fy0, 0)
        x1, y1, fx1, fy1 = min(x1, W), min(y1, H), min(fx1, W), min(fy1, H)
        if x1 - x0 < 6 or y1 - y0 < 6 or fx1 - fx0 < 12:
            continue
        # flow on the face box (upsampled so the mouth spans ~48 px), mouth = sub-box
        sc = 48.0 / max(x1 - x0, 1)
        A = cv2.resize(G[i - 1][fy0:fy1, fx0:fx1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        B = cv2.resize(G[i][fy0:fy1, fx0:fx1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        fl = dis.calc(A, B, None)
        vy = fl[..., 1] - np.median(fl[..., 1])     # remove head motion
        my0, my1 = int((y0 - fy0) * sc), int((y1 - fy0) * sc)
        mx0, mx1 = int((x0 - fx0) * sc), int((x1 - fx0) * sc)
        mid = int((mc[1] - fy0) * sc)
        up, lo = vy[my0:mid, mx0:mx1], vy[mid:my1, mx0:mx1]
        if up.size < 20 or lo.size < 20:
            continue
        speed[i] = (np.median(lo) - np.median(up)) / (mw * sc)   # + opening, - closing (mouth widths / frame)
    a = np.abs(speed)
    act = a > TH['mouth_speed']
    spans = []
    for s, e in _groups(np.nonzero(act)[0].tolist(), gap=6):
        seg = speed[s:e + 1]
        osc = int(np.sum(np.abs(np.diff(np.sign(seg[np.abs(seg) > TH['mouth_speed']]))) > 0))
        if e - s + 1 >= TH['mouth_span_min'] and osc >= TH['mouth_osc']:
            spans.append([int(s), int(e)])
    return dict(checked=True, face_frames=len(det) * 3, per_frame=speed.round(4).tolist(), spans=spans,
                detector='yunet-2023mar')


# ------------------------------------------------------------------ analyze
def analyze(clip_path, hints=None):
    """QC report for one clip (dict, JSON-serialisable). Cached in the global tier (keyed on file + hints)."""
    return dict(_analyze(os.path.abspath(clip_path), _norm_hints(hints)))


@memo('global', version=_version)
def _analyze(clip_path, hints):
    t0 = time.time()
    small, _, fps = _read(clip_path)
    n = len(small)
    if n < 5:
        return dict(version=VERSION, path=clip_path, frames=n, fps=fps, score=99.0, fail=True,
                    reasons=['clip unreadable or too short'])
    cap = cv2.VideoCapture(clip_path)
    Wn, Hn = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    h, w = small[0].shape[:2]
    S = Wn / w
    G = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in small]
    LAB = [cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.int16) for f in small]
    reasons = []

    # 1) camera jitter
    Ms = _camera(G)
    par = _path(Ms, np.float64([w / 2, h / 2]))
    hf = par - _smooth(par, 15)
    jit = np.hypot(hf[:, 0], hf[:, 1]) * S
    jrms, jpk = float(np.sqrt(np.mean(jit ** 2))), float(jit.max())
    suf = '_locked' if hints['locked'] else ('_people' if hints['people'] else '')
    lim_rms, lim_pk = TH['jitter_rms' + suf], TH['jitter_peak' + suf]
    if jrms > lim_rms:
        reasons.append(f'camera jitter {jrms:.2f} px rms > {lim_rms}')
    if jpk > lim_pk:
        reasons.append(f'camera jolt {jpk:.1f} px at frame {int(jit.argmax())} > {lim_pk}')

    # 2) transient smears (1-2 frame pops)
    trans = np.zeros(n)
    boxes = [None] * n
    for i in range(1, n - 1):
        B = LAB[i]
        dA, dC = np.abs(B - LAB[i - 1]), np.abs(B - LAB[i + 1])
        r = np.minimum(dA, dC)
        if i >= 2:
            r = np.maximum(r, np.minimum(np.abs(B - LAB[i - 2]), dC))
        if i + 2 < n:
            r = np.maximum(r, np.minimum(dA, np.abs(B - LAB[i + 2])))
        r = (r[..., 0] + 2 * (r[..., 1] + r[..., 2])).astype(np.float32)
        r = cv2.GaussianBlur(r, (0, 0), 2.0)
        m = (r > 18).astype(np.uint8)
        k, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if k > 1:
            j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            trans[i] = st[j, cv2.CC_STAT_AREA] / (h * w) * 100
            x, y, bw, bh = st[j, :4]
            boxes[i] = [int(x * S), int(y * S), int((x + bw) * S), int((y + bh) * S)]
    busy = hints['smoke'] or hints['water']
    base = float(np.median(trans[1:-1]))
    thr = max(TH['trans_floor_busy' if busy else 'trans_floor'], TH['trans_k_busy' if busy else 'trans_k'] * base)
    ev = []
    for s, e in _groups(np.nonzero(trans > thr)[0].tolist(), gap=1):
        bb = [b for b in boxes[s:e + 1] if b]
        box = [min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)]
        area = (box[2] - box[0]) * (box[3] - box[1]) / (Wn * Hn)
        pk = float(trans[s:e + 1].max())
        # blending the clean neighbours is only safe where they agree (static region, no ghosting)
        nd = 99.0
        if s > 1 and e < n - 1:
            x0, y0, x1, y1 = (int(v / S) for v in box)
            nd = float(cv2.absdiff(G[s - 1][y0:y1, x0:x1], G[e + 1][y0:y1, x0:x1]).mean())
        ev.append(dict(start=int(s), end=int(e), peak_pct=round(pk, 2), bbox=box, neighbour_diff=round(nd, 1),
                       patchable=bool(e - s + 1 <= TH['trans_patch_len'] and area < TH['trans_patch_area']
                                      and nd < TH['trans_patch_nd'])))
    lim = max(TH['trans_fail_pct_busy' if busy else 'trans_fail_pct'], thr)
    big = [e for e in ev if e['peak_pct'] >= lim and e['start'] > max(1, hints.get('skip_start', 0))]   # frame 0-1 pops: trim, don't fail
    if any(e['start'] <= 1 for e in ev):
        reasons_soft = 'first-frame pop (trim the first 2 frames)'
    else:
        reasons_soft = None
    if big:
        reasons.append(f'{len(big)} transient smear(s), worst {max(e["peak_pct"] for e in big):.1f}% '
                       f'at frame {max(big, key=lambda e: e["peak_pct"])["start"]}')

    # 3) sudden change
    chg = np.zeros(n)
    for i in range(1, n):
        d = cv2.GaussianBlur(cv2.absdiff(G[i], G[i - 1]), (0, 0), 2.5)
        chg[i] = float((d > 22).mean()) * 100
    med = np.median(chg[1:])
    z = (chg - med) / (np.median(np.abs(chg[1:] - med)) * 1.48 + 0.05)
    z[0] = 0
    sud = [dict(frame=int(i), z=round(float(z[i]), 1), area_pct=round(float(chg[i]), 1))
           for i in np.nonzero((z > TH['sudden_z']) & (chg > TH['sudden_area']))[0] if i > hints.get('skip_start', 0)]
    if sud:
        reasons.append(f'sudden change at frame(s) {[s["frame"] for s in sud][:5]}')

    # 4) drift (report only)
    t8 = [cv2.resize(g, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for g in G]
    corr = [float(np.corrcoef(t8[0], t)[0, 1]) if t8[0].std() > 0 and t.std() > 0 else 1.0 for t in t8]

    # 5) mouths
    mouth = dict(checked=False, spans=[], per_frame=[])
    if hints['people'] and not hints['faces_speaking']:
        mouth = _mouth(small, S, G, fps)
        if mouth['spans']:
            reasons.append(f'mouth moving (no lip-sync intended) frames {mouth["spans"]}')
    mouth['moving'] = bool(mouth['spans'])

    # per-frame badness (for best_window) and score
    bad = np.zeros(n)
    bad += np.clip(jit / lim_pk, 0, 3)
    bad += np.clip(trans / max(thr, 1e-3), 0, 5) * (trans > thr)
    for s in sud:
        bad[s['frame']] += 3
    for s, e in mouth['spans']:
        bad[s:e + 1] += 1.5
    score = (jrms / lim_rms) * (jrms > 0.6 * lim_rms) + sum(e['peak_pct'] / thr for e in ev) + 2 * len(sud) \
        + 2 * len(mouth['spans'])
    rep = dict(
        version=VERSION, path=clip_path, frames=n, fps=fps, width=Wn, height=Hn, hints=hints,
        jitter=dict(rms_px=round(jrms, 2), peak_px=round(jpk, 2), limit_rms=lim_rms, limit_peak=lim_pk,
                    per_frame=jit.round(2).tolist(), path=par.round(5).tolist(), path_hf=hf.round(5).tolist(),
                    scale=S, work_size=[w, h],
                    events=[[int(i), round(float(v), 1)] for i, v in enumerate(jit) if v > TH['jitter_event']]),
        transient=dict(baseline_pct=round(base, 2), threshold_pct=round(thr, 2),
                       per_frame=trans.round(2).tolist(), events=ev),
        sudden=dict(events=sud, per_frame_z=z.round(1).tolist()),
        drift=dict(corr_to_first=np.round(corr, 3).tolist(), min=round(min(corr), 3), end=round(corr[-1], 3)),
        mouth=mouth, per_frame_bad=bad.round(3).tolist(),
        score=round(float(score), 2), fail=bool(reasons), reasons=reasons,
        notes=[reasons_soft] if reasons_soft else [], secs=round(time.time() - t0, 2))
    return rep


# ------------------------------------------------------------------ best window
def best_window(report, n_frames):
    """(start, end_exclusive) of the cleanest n_frames span. Slight preference for early frames (i2v identity
    drifts with time)."""
    bad = np.asarray(report.get('per_frame_bad') or [], float)
    N = len(bad)
    n_frames = int(n_frames)
    if N == 0 or n_frames >= N:
        return 0, min(N, n_frames) if N else n_frames
    cost = bad + 0.002 * np.arange(N)
    c = np.concatenate([[0], np.cumsum(cost)])
    sums = c[n_frames:] - c[:-n_frames]
    s = int(np.argmin(sums + 1e-9 * np.arange(len(sums))))
    return s, s + n_frames


# ------------------------------------------------------------------ repair
def repair(clip_path, report, hints=None, stabilize=None):
    """Patched/stabilised copy (cached mp4, same size + fps), or clip_path when nothing applies.
    stabilize: None = only for hints.locked shots whose jitter exceeds 0.6x the limit."""
    hints = _norm_hints(hints or report.get('hints'))
    smears = [dict(start=e['start'], end=e['end'], bbox=e['bbox'])
              for e in report.get('transient', {}).get('events', []) if e.get('patchable')]
    j = report.get('jitter', {})
    if stabilize is None:
        stabilize = hints['locked'] and j.get('rms_px', 0) > 0.6 * j.get('limit_rms', 1.0) or \
            hints['locked'] and j.get('peak_px', 0) > 0.6 * j.get('limit_peak', 3.0)
    if not smears and not stabilize:
        return clip_path
    plan = dict(smears=smears, stab=bool(stabilize),
                path=j.get('path') if stabilize else None, scale=j.get('scale', 1.0), work=j.get('work_size'))
    return _repair(os.path.abspath(clip_path), plan)


def _lock_mats(path, scale, work, k0=0):
    """native-px 3x3 per frame: frame k -> the pose of frame k0 (the lock target), from the work-res camera path."""
    par = np.asarray(path, float)
    S, cw = float(scale), np.float64(work) / 2
    D, Di = np.diag([S, S, 1.0]), np.diag([1 / S, 1 / S, 1.0])
    T0 = _mat(par[min(k0, len(par) - 1)], cw)
    return [D @ T0 @ np.linalg.inv(_mat(p, cw)) @ Di for p in par]


def _lock_window(mats, W, H):
    """(zoom, cx, cy): the W:H window every warped frame covers (axis-aligned inner bounds of each frame's corners),
    as a zoom about its centre. Exact for shifts and zooms, a little conservative for rolls."""
    L, T, R, B = 0.0, 0.0, float(W), float(H)
    for M in mats:
        c = (M @ np.float64([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]]).T).T
        L, R = max(L, c[0, 0], c[2, 0]), min(R, c[1, 0], c[3, 0])
        T, B = max(T, c[0, 1], c[1, 1]), min(B, c[2, 1], c[3, 1])
    if R - L < 1 or B - T < 1:
        return 99.0, W / 2, H / 2
    return max(W / (R - L), H / (B - T)), (L + R) / 2, (T + B) / 2


def lock_crop(report, k0=0):
    """Zoom-in (fraction, 0.04 = 4 %) that locking the clip to frame k0 needs (clipqc report), or None."""
    j = report.get('jitter') or {}
    if not j.get('path') or not j.get('work_size') or not report.get('width'):
        return None
    mats = _lock_mats(j['path'], j.get('scale', 1.0), j['work_size'], k0)
    return round(_lock_window(mats[k0:], report['width'], report['height'])[0] - 1, 4)


def heal_frames(extra, th=None):
    """{cls: [frame, ...]} for the localised smart-check defects (luma dip, frozen run) of a measure_extra result: the
    R0 window terms (stages adds them to per_frame_bad in act mode only)."""
    th = dict(TH_EXTRA, **(th or {}))
    if not extra or not extra.get('ok'):
        return {}
    L = np.asarray(extra['luma'], float)
    n = len(L)
    base = np.array([np.median(L[max(0, i - 6):i]) if i else L[0] for i in range(n)])
    dip = [i for i in range(3, n) if base[i] > 3 and L[i] < (1 - th['dip_drop']) * base[i]]
    e = np.asarray(extra['energy'], float)
    frozen, run = [], []
    for i in range(1, n):
        if e[i] < th['frozen_diff']:
            run.append(i)
        else:
            frozen += run if len(run) + 1 >= th['frozen_run'] else []
            run = []
    frozen += run if len(run) + 1 >= th['frozen_run'] else []
    return {k: v for k, v in (('luma_dip', dip), ('frozen', frozen)) if v}


def heal_smears(report, max_len=3):
    """R2 candidates: transient smears the patch cannot fix (not patchable), at most max_len frames, away from the
    clip's ends (both clean neighbours exist) -> [[start, end]]."""
    n = int(report.get('frames') or 0)
    return [[e['start'], e['end']] for e in (report.get('transient') or {}).get('events', [])
            if not e.get('patchable') and e['end'] - e['start'] + 1 <= max_len and 0 < e['start'] and e['end'] < n - 1]


def heal_repair(clip_path, report, actions, k0=0, cap=0.05):
    """One repair plan for the act-mode R1/R2 actions (vf/heal.py decide_cheap) -> cached mp4, or clip_path when none
    applies. The plan dict carries only the keys of the actions asked for, so every action set has its own cache key
    and the keys of repair() (smear patch, stabilise) are unchanged."""
    acts = {a['action'] for a in actions}
    j = report.get('jitter') or {}
    plan = dict(smears=[], stab=False, path=None, scale=j.get('scale', 1.0), work=j.get('work_size'))
    spans = heal_smears(report) if 'resynth' in acts else []
    if spans:   # no smear span: nothing to resynthesise (an empty key made a lossy copy that changed nothing)
        plan['resynth'] = spans
    if 'deflicker' in acts:
        plan['deflicker'] = dict(win=15)
    if 'colour_hold' in acts:
        plan['colour_hold'] = dict(ref=int(k0), win=9, ab=True)   # ab: a, b only (a new key: L was matched too)
    if 'lock' in acts and j.get('path'):
        plan['lock'] = dict(path=j['path'], ref=int(k0), cap=float(cap))
    if len(plan) == 5:
        return clip_path
    return _repair(os.path.abspath(clip_path), plan)


def _write(frames, fps, out):
    from .render import ffmpeg
    h, w = frames[0].shape[:2]
    p = subprocess.Popen([ffmpeg(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                          '-s', f'{w}x{h}', '-r', f'{fps:.6f}', '-i', '-', '-c:v', 'libx264', '-crf', '14',
                          '-preset', 'medium', '-pix_fmt', 'yuv420p', '-f', 'mp4', out], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError('clipqc: ffmpeg encode failed')


@memo_file('global', '.mp4', version=VERSION + '-repair')
def _repair(clip_path, plan, out=None):
    _, F, fps = _read(clip_path, full=True)
    n = len(F)
    H, W = F[0].shape[:2]
    F = [f.astype(np.float32) for f in F]
    bad = set()
    for e in plan['smears']:
        bad.update(range(e['start'], e['end'] + 1))
    for e in plan['smears']:
        p = e['start'] - 1
        while p in bad and p > 0:
            p -= 1
        q = e['end'] + 1
        while q in bad and q < n - 1:
            q += 1
        p, q = max(p, 0), min(q, n - 1)
        x0, y0, x1, y1 = e['bbox']
        pw, ph = int(0.15 * (x1 - x0)) + 8, int(0.15 * (y1 - y0)) + 8
        x0, y0, x1, y1 = max(x0 - pw, 0), max(y0 - ph, 0), min(x1 + pw, W), min(y1 + ph, H)
        m = np.zeros((H, W), np.float32)
        m[y0:y1, x0:x1] = 1
        sig = 0.15 * min(x1 - x0, y1 - y0) + 4
        m = cv2.GaussianBlur(m, (0, 0), sig)
        m = np.clip(m / max(m.max(), 1e-6), 0, 1)[..., None]
        for k in range(e['start'], e['end'] + 1):
            a = (k - p) / max(q - p, 1)
            patch = (1 - a) * F[p] + a * F[q]
            F[k] = F[k] * (1 - m) + patch * m
    # act-mode heal actions (heal_repair): only in plans that name them, so older plans make the same file
    for s, e in plan.get('resynth') or []:   # R2 CPU fallback: whole frames blended from the clean neighbours
        p, q = max(s - 1, 0), min(e + 1, n - 1)
        for k in range(s, e + 1):
            a = (k - p) / max(q - p, 1)
            F[k] = (1 - a) * F[p] + a * F[q]
    if plan.get('deflicker'):   # gain toward the rolling median brightness (dips and pumping)
        Y = np.array([float(f.mean()) for f in F])
        r = int(plan['deflicker']['win']) // 2
        Yp = np.pad(Y, r, mode='reflect') if n > r else Y
        med = np.array([np.median(Yp[k:k + 2 * r + 1]) for k in range(n)]) if n > r else Y
        for k in range(n):
            F[k] = F[k] * float(np.clip(med[k] / max(Y[k], 1e-3), 0.6, 1.8))
    if plan.get('colour_hold'):   # per-frame a, b mean/std, smoothed over time, moved back to the first frames'
        # (colour only: L is never touched, so a declared dip, flash or exposure change stays as it is)
        ch = plan['colour_hold']
        k0 = min(int(ch['ref']), max(n - 3, 0))
        st = []
        for f in F:
            x = cv2.cvtColor(cv2.resize(np.clip(f, 0, 255).astype(np.uint8), (max(W // 4, 8), max(H // 4, 8)),
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
            st.append(np.concatenate([x.mean(0), x.std(0) + 1e-3]))
        st = np.array(st)
        ref = np.median(st[k0:k0 + 3], 0)
        sm = _smooth(st, int(ch['win']))
        for k in range(n):
            m_, s_ = sm[k, 1:3], np.maximum(sm[k, 4:], 1e-3)
            lab = cv2.cvtColor(np.clip(F[k], 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[..., 1:] = (lab[..., 1:] - m_) * (ref[4:] / s_) + ref[1:3]
            F[k] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    if plan.get('lock'):   # undo the AI camera: every frame warped to the first kept frame's pose, cropped to cover
        lk = plan['lock']
        k0 = int(lk['ref'])
        mats = _lock_mats(lk['path'], plan['scale'], plan['work'], k0)
        z, cx, cy = _lock_window(mats[k0:], W, H)
        z = min(z, 1 + float(lk['cap']))
        Z = np.float64([[z, 0, W / 2 - z * cx], [0, z, H / 2 - z * cy], [0, 0, 1]])
        for k, M in enumerate(mats[:n]):
            F[k] = cv2.warpAffine(F[k], (Z @ M)[:2], (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if plan['stab'] and plan['path']:
        par = np.asarray(plan['path'], float)
        sm = _smooth(par, 15)
        S = float(plan['scale'])
        cw = np.float64(plan['work']) / 2
        D, Di = np.diag([S, S, 1.0]), np.diag([1 / S, 1 / S, 1.0])
        cx, cy = W / 2, H / 2
        corners = np.float64([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]])
        mats, disp = [], 0.0
        for p_, s_ in zip(par, sm):
            # frame i -> where it would be on the smoothed path: C~ C^-1 (work res), then to native px
            M = (D @ _mat(s_, cw) @ np.linalg.inv(_mat(p_, cw)) @ Di)[:2]
            mats.append(M)
            disp = max(disp, float(np.abs(corners @ M.T - corners[:, :2]).max()))
        z = 1 + min(0.03, 2 * disp / min(W, H))
        Z = np.float64([[z, 0, cx - z * cx], [0, z, cy - z * cy], [0, 0, 1]])
        for k, M in enumerate(mats):
            A = (Z @ np.vstack([M, [0, 0, 1]]))[:2]
            F[k] = cv2.warpAffine(F[k], A, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    _write([np.clip(f, 0, 255).astype(np.uint8) for f in F], fps, out)


# ------------------------------------------------------------------ smart checks (report only)
# docs/design/smart-harness.md P2: measurements in their own memo (the _analyze keys stay as they are) and thresholds
# only in verdict_extra, so tuning never re-measures a clip. Every threshold is an estimate (est) until it is
# calibrated on the GPU PC's labelled clips; nothing re-rolls, repairs or fails a build on these notes yet.
TH_EXTRA = dict(
    move_pct=2.5, move_log_s=0.03, move_rot_deg=0.8,   # low-frequency AI camera path: net translation (% of the short
    move_mono=0.7, people_k=1.5,                       # side), |log scale|, roll; steady = end > 0.7 x max; x1.5 people
    colour_ref_de=6.0,                                 # dE_ab, middle third of the clip vs the keyframe (JND ~2.3)
    colour_drift_de=4.0, colour_ratio=1.15,            # end vs first frames: dE_ab; contrast / chroma ratio
    dip_drop=0.18, dip_frames=14,                      # checks.GATES, applied to the clip
    pump_pct=3.0,                                      # detrended luma amplitude, % of the mean
    still_pct=0.5,                                     # % of the frame that moves (> 4 grey levels) per frame pair
    frozen_diff=0.01, frozen_run=6,                    # identical: mean |grey diff| per pair (0-255, work res)
    wobble_px=1.0,                                     # p95 background flow residual vs the global similarity (work px)
    identity_drop=0.08,                                # SFace score, first -> last sampled frames (cast-locked shots)
)
# `gen: {qc: {<key>: false}}` turns a group of notes off for one shot
EXTRA_OPTOUT = dict(camera_move=('camera_move', 'doubled_move'), colour=('colour_ref', 'colour_drift'),
                    pump=('luma_dip', 'luma_pump'), motion=('no_motion', 'frozen'), wobble=('wobble',),
                    identity_curve=('identity_drift',))


def measure_extra(clip_path, ref_image=None):
    """Smart-check measurements of one clip (dict, JSON-serialisable; cached in the global tier, keyed on the clip's
    and the reference image's content). ref_image: the shot's approved keyframe (the colour reference)."""
    return dict(_measure_extra(os.path.abspath(clip_path), os.path.abspath(ref_image) if ref_image else None))


def _lab(img):
    """CIE Lab (L 0-100) of a BGR uint8 image."""
    return cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


@memo('global')
def _measure_extra(clip_path, ref_path=None):
    t0 = time.time()
    small, _, fps = _read(clip_path)
    n = len(small)
    if n < 5:
        return dict(frames=n, fps=fps, ok=False)
    h, w = small[0].shape[:2]
    G = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in small]
    # 1) low-frequency camera path (the jitter check's tracks, smoothed): AI pans, zooms and rolls. Each frame's grey
    # is matched to frame 0's mean/std first: a luma dip or pump otherwise breaks the trackers into a fake move
    m0, s0 = float(G[0].mean()), float(G[0].std()) + 1e-3
    Ms = _camera([cv2.convertScaleAbs(g, alpha=s0 / (float(g.std()) + 1e-3),
                                      beta=m0 - float(g.mean()) * s0 / (float(g.std()) + 1e-3)) for g in G])
    lf = _smooth(_path(Ms, np.float64([w / 2, h / 2])), 15)
    tr = np.hypot(lf[:, 0], lf[:, 1]) / min(w, h) * 100
    steady = lambda v: round(float(abs(v[-1]) / max(np.abs(v).max(), 1e-9)), 3)
    cam = dict(move_pct=round(float(tr.max()), 3), end_pct=round(float(tr[-1]), 3), mono_move=steady(tr),
               log_s=round(float(np.abs(lf[:, 2]).max()), 4), mono_scale=steady(lf[:, 2]),
               rot_deg=round(float(np.degrees(np.abs(lf[:, 3]).max())), 3), mono_rot=steady(lf[:, 3]))
    # 2) colour: per-frame Lab mean, contrast (L std) and mean chroma
    lab, con, chroma = [], [], []
    for f in small:
        x = _lab(f)
        lab.append(x.reshape(-1, 3).mean(0))
        con.append(float(x[..., 0].std()))
        chroma.append(float(np.hypot(x[..., 1], x[..., 2]).mean()))
    lab = np.array(lab)
    ref = None
    if ref_path:
        im = cv2.imread(ref_path)
        if im is not None:
            ref = _lab(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)).reshape(-1, 3).mean(0)
    # 3) luma series and its detrended high-frequency part (pumping)
    L = lab[:, 0]
    hf = L - _smooth(L, max(5, int(round(fps / 2)) | 1))
    # 4) motion per frame pair (lightly blurred grey, so encoder noise does not count): mean |diff| and moving area
    B = [cv2.GaussianBlur(g, (0, 0), 1.0).astype(np.float32) for g in G]
    D = [np.abs(B[i] - B[i - 1]) for i in range(1, n)]
    energy = [0.0] + [float(d.mean()) for d in D]
    moving = [0.0] + [float((d > 4).mean() * 100) for d in D]
    # 5) structure wobble: dense flow minus the pair's global similarity, textured pixels away from the border
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    m = max(4, int(0.08 * min(w, h)))
    wob = [0.0] * n
    for i in range(1, n, max(1, (n - 1) // 20)):
        a, M = G[i - 1], Ms[i - 1]
        fl = dis.calc(a, G[i], None)
        r = np.hypot(fl[..., 0] - (M[0, 0] * xx + M[0, 1] * yy + M[0, 2] - xx),
                     fl[..., 1] - (M[1, 0] * xx + M[1, 1] * yy + M[1, 2] - yy))[m:-m, m:-m]
        gm = cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))[m:-m, m:-m]
        tex = gm > max(20.0, float(np.percentile(gm, 50)))
        if tex.sum() > 200:
            wob[i] = float(np.percentile(r[tex], 95))
    return dict(frames=n, fps=fps, ok=True, work_size=[w, h], camera=cam,
                lab=lab.round(2).tolist(), contrast=np.round(con, 2).tolist(), chroma=np.round(chroma, 2).tolist(),
                ref_lab=None if ref is None else ref.round(2).tolist(), luma=L.round(2).tolist(),
                luma_hf=hf.round(3).tolist(), energy=np.round(energy, 3).tolist(),
                moving=np.round(moving, 3).tolist(), wobble=np.round(wob, 3).tolist(),
                secs=round(time.time() - t0, 2))


def _de(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def verdict_extra(extra, hints=None, th=None):
    """Report items from measure_extra (+ optional extra['identity']: SFace scores of sampled frames, in order):
    [dict(cls, severity 'info'|'warn', evidence)]. Pure; thresholds are an argument (defaults TH_EXTRA).
    hints: skip_start, people, cam_move (the compositor moves this shot), motion (the motion prompt asks for motion),
    allow_dip, and EXTRA_OPTOUT keys set to False."""
    th = dict(TH_EXTRA, **(th or {}))
    hints = dict(hints or {})
    if not extra or not extra.get('ok'):
        return []
    off = {c for key, cls in EXTRA_OPTOUT.items() if hints.get(key) is False for c in cls}
    n = int(extra['frames'])
    k0 = min(int(hints.get('skip_start') or 0), max(0, n - 8))   # frames the edit drops anyway
    out = []

    def add(cls, sev, why, **ev):
        if cls not in off:
            out.append(dict(cls=cls, severity=sev, evidence=dict(why=why, **ev)))

    # camera: an AI move nobody asked for (the compositor makes every camera move)
    c = extra['camera']
    k = th['people_k'] if hints.get('people') else 1.0
    moved = []
    if c['move_pct'] > th['move_pct'] * k:
        moved.append((f"moves {c['move_pct']:.1f} % of the short side", c['mono_move']))
    if c['log_s'] > th['move_log_s'] * k:
        moved.append((f"zooms (|log scale| {c['log_s']:.3f})", c['mono_scale']))
    if c['rot_deg'] > th['move_rot_deg'] * k:
        moved.append((f"rolls {c['rot_deg']:.2f} deg", c['mono_rot']))
    if moved:
        steady = max(v for _, v in moved) > th['move_mono']
        why = 'AI camera ' + ', '.join(t for t, _ in moved) + (' (steady drift)' if steady else ' (wanders)')
        if hints.get('cam_move'):
            add('doubled_move', 'warn', why + ' while `camera:` also moves the shot', **c)
        else:
            add('camera_move', 'warn' if steady else 'info', why, **c)

    # colour: against the keyframe, and drift inside the clip
    lab = np.asarray(extra['lab'], float)
    first = np.median(lab[k0:k0 + 3], 0)
    if extra.get('ref_lab') is not None:
        mid = np.median(lab[max(k0, n // 3):max(k0, n // 3) + max(1, n // 3)], 0)
        d = _de(mid, extra['ref_lab'])
        if d > th['colour_ref_de']:
            add('colour_ref', 'warn', f"dE {d:.1f} off the keyframe colour (> {th['colour_ref_de']:g})",
                de=round(d, 2), clip_lab=mid.round(1).tolist(), ref_lab=extra['ref_lab'])
    late = slice(max(k0 + 3, n - max(3, n // 3)), n)
    d_end = _de(np.median(lab[late], 0), first)
    ratio = lambda v: float(np.median(np.asarray(v, float)[late]) / max(np.median(np.asarray(v, float)[k0:k0 + 3]),
                                                                         1e-6))
    rc, rs = ratio(extra['contrast']), ratio(extra['chroma'])
    bad = [f'dE {d_end:.1f} from the first frames'] if d_end > th['colour_drift_de'] else []
    bad += [f'contrast x{rc:.2f}'] if max(rc, 1 / max(rc, 1e-6)) > th['colour_ratio'] else []
    bad += [f'chroma x{rs:.2f}'] if max(rs, 1 / max(rs, 1e-6)) > th['colour_ratio'] else []
    if bad:
        add('colour_drift', 'warn', 'colour drifts within the clip: ' + ', '.join(bad),
            de_end=round(d_end, 2), contrast_ratio=round(rc, 3), chroma_ratio=round(rs, 3))

    # luma: a dip that comes back (the checks.playback rule, on the clip) and pumping
    L = np.asarray(extra['luma'], float)
    if not hints.get('allow_dip'):
        dw = int(th['dip_frames'])
        for i in range(k0 + 3, n - 2):
            base = float(np.median(L[max(k0, i - 6):i]))
            win = L[i:i + dw]
            j = int(np.argmin(win))
            after = L[min(i + dw, n - 1)]
            if base > 3 and win[j] < (1 - th['dip_drop']) * base and abs(after - base) < 0.12 * base:
                add('luma_dip', 'warn', f'brightness {base:.0f} -> {win[j]:.0f} ({(1 - win[j] / base) * 100:.0f} % '
                    f'dip) at frame {i + j} and back', frame=i + j, drop_pct=round((1 - win[j] / base) * 100, 1))
                break
        hf = np.asarray(extra['luma_hf'], float)[k0:]
        amp = float(np.sqrt(2) * hf.std() / max(L[k0:].mean(), 1e-6) * 100) if len(hf) > 4 else 0.0
        if amp > th['pump_pct']:
            add('luma_pump', 'warn', f"brightness pumps {amp:.1f} % (detrended, > {th['pump_pct']:g} %)",
                amp_pct=round(amp, 2))

    # motion: the prompt asks for motion but the clip barely moves; a frozen run inside a moving clip
    e = np.asarray(extra['energy'], float)[k0 + 1:]
    if len(e):
        med = float(np.median(np.asarray(extra['moving'], float)[k0 + 1:]))
        if hints.get('motion') and med < th['still_pct']:
            add('no_motion', 'warn', f"the clip barely moves ({med:.2f} % of the frame < {th['still_pct']:g} %) "
                'although the motion prompt asks for motion', moving_pct=round(med, 3))
        run = best = 0
        for v in e:
            run = run + 1 if v < th['frozen_diff'] else 0
            best = max(best, run)
        if best + 1 >= th['frozen_run'] and med >= th['still_pct']:
            add('frozen', 'info', f'{best + 1} identical frames in a row', frames=best + 1)

    # structure wobble: the background bends in a way the camera does not explain
    wv = [v for v in extra['wobble'][k0 + 1:] if v > 0]
    if wv:
        p = float(np.median(wv))
        if p > th['wobble_px'] * k:
            add('wobble', 'warn', f"background flow residual p95 {p:.2f} px (> {th['wobble_px'] * k:g}): "
                'structures wobble', px=round(p, 3))

    # identity over time (cast-locked shots: the scores the cast gate already measured)
    ids = [v for v in (extra.get('identity') or []) if v is not None]
    if len(ids) >= 2:
        q = max(1, len(ids) // 3)
        drop = float(np.mean(ids[:q]) - np.mean(ids[-q:]))
        if drop > th['identity_drop']:
            add('identity_drift', 'warn', f'identity falls {drop:.3f} from the first to the last sampled frames',
                drop=round(drop, 3), scores=ids)
    return out


if __name__ == '__main__':  # python -m vf.clipqc clip.mp4 [locked,people,smoke,water,faces_speaking]
    import sys
    hs = {k: True for k in (sys.argv[2].split(',') if len(sys.argv) > 2 else [])}
    if hs and 'people' not in hs:
        hs['people'] = False
    r = analyze(sys.argv[1], hs or None)
    print(json.dumps({k: v for k, v in r.items() if k not in ('per_frame_bad',)}, default=str)[:4000])
