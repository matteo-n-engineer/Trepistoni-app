# Aggiustamenti attorno a homr, senza toccarne il codice, per parti a rigo singolo:
# - fake book e manoscritti stampano la chiave solo sul primo rigo: negli altri il lettore ne inventa una;
# - righi vicini scambiati per un pianoforte.
import cv2, numpy as np
from homr.model import MultiStaff
from homr.transformer.vocabulary import EncodedSymbol
N = 'CDEFGAB'
MEZZO = {'G': 4, 'F': 3, 'C': 0}  # nota della chiave, come gradino
OTT = {'G': 4, 'F': 3, 'C': 4}
stato = {'chiave': None, 'campione': None, 'singoli': False}

def centro(c):  # gradino della riga di mezzo: clef_G2 -> Si4
    s, riga = c[5], int(c[6])
    return OTT[s] * 7 + MEZZO[s] + (3 - riga) * 2

def separa(righi):
    if any(len(r.staffs) != 1 for r in righi): return righi
    doppi = [r for r in righi if r.staffs[0].is_grandstaff]
    if not doppi or len(doppi) * 2 > len(righi) - len(doppi): return righi
    out, sx, dx = [], min(r.staffs[0].min_x for r in righi), max(r.staffs[0].max_x for r in righi)
    def intero(s):  # il taglio in due accorcia i righi: torno alla larghezza degli altri
        t = s.extend_to_x_range(int(sx), int(dx)); t.symbols = s.symbols; return t
    for r in righi:
        p = r.staffs[0].split() if r.staffs[0].is_grandstaff else None
        out += [MultiStaff([intero(s)], []) for s in p] if p else [r]
    print('Separati', len(doppi), 'finti pianoforti')
    return out

def incolla(im, staff, campione):
    """Mette la chiave del primo rigo davanti a questo, e dice come tornare alle coordinate di prima."""
    pezzo, r0 = campione
    g = staff.grid[0].y; y0, y1 = float(g[0]), float(g[-1]); H, W = im.shape[:2]
    k = (y1 - y0) / (r0[1] - r0[0]); w = max(8, int(pezzo.shape[1] * k))
    m = np.float32([[k, 0, 0], [0, k, y0 - r0[0] * k]])
    p = cv2.warpAffine(pezzo, m, (w, H), borderValue=255 if im.ndim == 2 else (255, 255, 255), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    u = (y1 - y0) / 4; grigio = im if im.ndim == 2 else im[:, :, 0]
    righe = np.stack([(grigio[max(0, int(y) - 3):int(y) + 4] < 150).any(axis=0) for y in g]).sum(axis=0) >= 4
    v = np.where(np.convolve(righe[:int(staff.min_x + 3 * u)], np.ones(6), 'valid') >= 6)[0]
    x0 = int(v[0]) if len(v) else max(0, int(staff.min_x)); spessa = False
    # la prima stanghetta semplice sparisce, quella spessa del ritornello resta
    a, b = int(y0) + 2, int(y1) - 1; f = grigio[a:b, max(0, x0 - int(u)):x0 + int(1.6 * u)] < 128
    piene = np.where(f.mean(axis=0) > .85)[0]; base = max(0, x0 - int(u))
    if len(piene) and len(piene) < .55 * u: x0 = base + int(piene[-1]) + 2
    elif len(piene): x0 = base + int(piene[0]); spessa = True
    unito = np.concatenate([p, im[:, x0:]], axis=1); z = W / unito.shape[1]
    out = np.full_like(im, 255); h = int(H * z); dy = (H - h) // 2
    out[dy:dy + h] = cv2.resize(unito, (W, h), interpolation=cv2.INTER_AREA)
    return out, lambda x, y: (x / z - w + x0, (y - dy) / z), spessa

def suona(s): return s.rhythm.startswith(('note', 'rest', 'measureRest'))

def rigo(r, d):  # note spostate dalla chiave inventata a quella vera; l'armatura letta li' non vale
    out = []
    for s in r:
        if s.rhythm.startswith('clef'): s.rhythm = stato['chiave']
        elif s.rhythm.startswith('keySignature'): continue
        elif d and s.rhythm.startswith('note') and len(s.pitch) >= 2 and s.pitch[0] in N:
            k = int(s.pitch[1:]) * 7 + N.index(s.pitch[0]) + d
            s.pitch = N[k % 7] + str(k // 7)
        out.append(s)
    return out

def installa(M, SP):
    vero, leggi = M.parse_staffs, SP.parse_staff_tromr
    def uno(staff_image, staff, config):
        r = leggi(staff_image=staff_image, staff=staff, config=config)
        if not stato['singoli']: return r
        c = next((s.rhythm for s in r if s.rhythm.startswith('clef')), None)
        if stato['chiave'] is None:
            stato['chiave'] = c if c and c[5] in 'GF' else 'clef_G2'
            if c == stato['chiave']:
                g = staff.grid[0].y; u = (g[-1] - g[0]) / 4; x = max(0, int(staff.min_x))
                stato['campione'] = (staff_image[:, x:x + int(3.2 * u)].copy(), (float(g[0]), float(g[-1])))
        giusta = stato['chiave']
        if c is None or c == giusta: return r
        if stato['campione'] is not None:
            im, torna, spessa = incolla(staff_image, staff, stato['campione'])
            q = leggi(staff_image=im, staff=staff, config=config)
            if next((s.rhythm for s in q if s.rhythm.startswith('clef')), None) == giusta and any(map(suona, q)):
                for s in q:
                    if s.coordinates is not None:
                        v = np.asarray(s.coordinates, dtype=float).reshape(-1)
                        if len(v) >= 2: s.coordinates = torna(v[0], v[1])
                # stanghette rimaste prima della prima nota: contano solo se aprono un ritornello
                i = next(k for k, s in enumerate(q) if suona(s))
                q = [s for k, s in enumerate(q) if k >= i or 'barline' not in s.rhythm]
                if spessa and not any(s.rhythm == 'repeatStart' for s in q):
                    i = next(k for k, s in enumerate(q) if suona(s)); q.insert(i, EncodedSymbol('repeatStart'))
                print('Rigo riletto con la chiave giusta'); return rigo(q, 0)
        print('Rigo riportato alla chiave giusta'); return rigo(r, centro(giusta) - centro(c))
    def parse(debug, righi, *a, **k):
        righi = separa(righi)
        stato['singoli'] = all(len(r.staffs) == 1 and not r.staffs[0].is_grandstaff for r in righi)
        return vero(debug, righi, *a, **k)
    M.parse_staffs, SP.parse_staff_tromr = parse, uno
