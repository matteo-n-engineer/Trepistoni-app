# Aggiustamenti attorno a homr, senza toccarne il codice, per parti a rigo singolo:
# - fake book e manoscritti stampano la chiave solo sul primo rigo: negli altri il lettore ne inventa una.
#   Prima guardo se la chiave e' stampata davvero: se c'e' non tocco niente (puo' essere un cambio vero),
#   se manca incollo l'ultima valida con la sua armatura e faccio rileggere, se non e' chiaro segno il rigo;
# - righi vicini scambiati per un pianoforte.
import re, cv2, numpy as np, ripeti, terzine, soloaccordi, coerenza, duerighi
from collections import Counter
from fractions import Fraction
from homr.model import MultiStaff
from homr.transformer import vocabulary as V
from homr.transformer.vocabulary import EncodedSymbol, empty
N = 'CDEFGAB'
MEZZO = {'G': 4, 'F': 3, 'C': 0}  # nota della chiave, come gradino
OTT = {'G': 4, 'F': 3, 'C': 4}
stato = {'singoli': False}
def azzera(): stato.update(chiave=None, campioni={}, righi=0, dubbi=[], segni=[], nudi=0, arm=0, strana=False)
def pagina(): stato.update(righi=0, dubbi=[], segni=[])
azzera()

def centro(c):  # gradino della riga di mezzo: clef_G2 -> Si4
    s, riga = c[5], int(c[6])
    return OTT[s] * 7 + MEZZO[s] + (3 - riga) * 2

def uniti(im, s, t):
    """Righi suonati insieme? Allora sul foglio li unisce la linea in testa al sistema, o almeno tre stanghette che attraversano lo spazio."""
    g = im if im.ndim == 2 else im[:, :, 0]; H, W = g.shape; u = float(min(s.average_unit_size, t.average_unit_size))
    sotto = [(p.x, p.y[-1]) for p in s.grid]; sopra = [(p.x, p.y[0]) for p in t.grid]
    pend = float(np.polyfit(*zip(*sotto), 1)[0]) if len(sotto) > 2 else 0.  # foglio storto: le stanghette pendono
    sx, dx = min(s.min_x, t.min_x), max(s.max_x, t.max_x); xs = np.arange(max(0, int(sx - 1.5 * u)), min(W, int(dx + 1.5 * u)))
    y0 = np.interp(xs, *zip(*sotto)) + .3 * u; y1 = np.interp(xs, *zip(*sopra)) - .3 * u; n = int(np.median(y1 - y0))
    if n < u: return True  # troppo vicini per dirlo
    b = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(5 * u) | 1, 18)
    b = cv2.dilate(b, np.ones((3, max(3, int(.2 * u) | 1)), np.uint8))
    Y = y0 + np.linspace(0, 1, n)[:, None] * (y1 - y0); X = xs - pend * (Y - (y0 + y1) / 2)
    piene = b[np.clip(Y.round().astype(int), 0, H - 1), np.clip(X.round().astype(int), 0, W - 1)].mean(axis=0) > .93
    d = np.diff(np.concatenate([[0], piene.astype(np.int8), [0]])); linee = []
    for a, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        x = ((xs[a] + xs[e - 1]) / 2 - sx) / u
        if not linee or x - linee[-1] > 3: linee.append(x)
    return len(linee) > 2 or bool(linee) and abs(linee[0]) < 2

def dividi(im, righi):
    """homr accoppia volentieri righi singoli scritti a mano: dove sul foglio nessuna linea li unisce, li stacco."""
    out, tagli = [], 0
    for r in righi:
        S = []
        for s in r.staffs:
            p = s.split() if s.is_grandstaff else None
            if p and not uniti(im, *p):
                q = [t.extend_to_x_range(int(s.min_x), int(s.max_x)) for t in p]
                for t, v in zip(q, p): t.symbols = v.symbols
                S += q
            else: S.append(s)
        gruppi = [[S[0]]]
        for s, t in zip(S, S[1:]):
            a = s.split() if s.is_grandstaff else None; b = t.split() if t.is_grandstaff else None
            if uniti(im, a[1] if a else s, b[0] if b else t): gruppi[-1].append(t)
            else: gruppi.append([t]); tagli += 1
        out += [r] if len(gruppi) == 1 and len(S) == len(r.staffs) else [MultiStaff(g, []) for g in gruppi]
    if tagli: print('Staccati', tagli, 'righi che nessuna linea unisce')
    return out

def separa(righi):
    """Finti pianoforti e finti sistemi a piu' righi: se quasi tutta la pagina e' a rigo singolo, lo e' tutta."""
    soli = sum(len(r.staffs) == 1 and not r.staffs[0].is_grandstaff for r in righi); finti = len(righi) - soli
    if not finti or finti * 2 > soli: return righi
    out, sx, dx = [], min(s.min_x for r in righi for s in r.staffs), max(s.max_x for r in righi for s in r.staffs)
    def intero(s):  # il taglio in due accorcia i righi: torno alla larghezza degli altri
        t = s.extend_to_x_range(int(sx), int(dx)); t.symbols = s.symbols; return t
    for r in righi:
        if len(r.staffs) == 1 and not r.staffs[0].is_grandstaff: out.append(r); continue
        for s in r.staffs:
            p = s.split() if s.is_grandstaff else None
            out += [MultiStaff([intero(q)], []) for q in p] if p else [MultiStaff([s], [])]
    print('Separati', finti, 'finti pianoforti')
    return out

def pieno(im, s):
    """Quanto inchiostro c'e' negli spazi del rigo, righe escluse: 0 un rigo vuoto, circa 0,1 la musica, oltre 0,15 una scritta grossa."""
    g = im if im.ndim == 2 else im[:, :, 0]; u = float(s.average_unit_size); a = b = 0
    zona = g[max(0, int(s.min_y)):int(s.max_y) + 1, max(0, int(s.min_x)):int(s.max_x) + 1]
    buio = .55 * float(np.percentile(zona, 80)) if zona.size else 128
    for p, q in zip(s.grid, s.grid[1:]):
        for y, z in zip(p.y, p.y[1:]):
            t = g[max(0, int(y + .3 * u)):int(z - .3 * u) + 1, max(0, int(p.x)):int(q.x)]; a += int((t < buio).sum()); b += t.size
    return a / b if b else 0.

def testata(im, s):  # la chiave stampata all'inizio del rigo, sulla pagina
    u = float(s.average_unit_size); x = max(0, int(s.min_x - 2 * u))
    try: return stampata(inchiostro(im[:, x:int(s.min_x + 16 * u)], [float(y) for y in s.grid[0].y]))
    except Exception: return None

def griglia(im, s):
    """Un rigo di battute vuote, come quelle sotto gli accordi degli assoli: niente note, ma le stanghette ci sono."""
    u = float(s.average_unit_size); g = s.grid; Y = np.array([[float(y) for y in p.y] for p in g]); X = np.array([float(p.x) for p in g]); alto = int(4 * u)
    a, z = max(0, int(X[0] - u)), min(im.shape[1], int(X[-1] + u)); m = np.interp(np.arange(a, z), X, Y[:, 2]); q = im if im.ndim == 2 else im[:, :, 0]
    dritto = cv2.remap(q, np.tile(np.arange(a, z, dtype=np.float32), (2 * alto, 1)), (m[None] + np.arange(-alto, alto)[:, None]).astype(np.float32), cv2.INTER_LINEAR, borderValue=255)
    ys = list(np.median(Y - Y[:, 2:3], axis=0) + alto); bar = [p for p in ripeti.segni(dritto, ys)[0] if u < p[0] < z - a - 3 * u]
    return len(bar) > 1

def allunga(im, righi):
    """Un rigo di cui homr ha trovato solo un pezzo, mentre sul foglio le cinque righe vanno da un margine all'altro come le altre."""
    if len(righi) < 4: return righi
    S = [r.staffs[0] for r in righi]; sx, dx = float(np.median([s.min_x for s in S])), float(np.median([s.max_x for s in S])); g = im if im.ndim == 2 else im[:, :, 0]; out = []
    for r, s in zip(righi, S):
        u = float(s.average_unit_size)
        if max(s.min_x - sx, dx - s.max_x) > 2 * u:  # basta che manchi la chiave
            Y = np.median([p.y for p in s.grid], axis=0); d = max(1, int(.25 * u)); buio = .55 * float(np.percentile(g[int(Y[0]):int(Y[4]) + 1], 90))
            manca = [x for x in range(int(sx + u), int(dx - u)) if not s.min_x <= x <= s.max_x]
            if manca and min((g[max(0, int(y) - d):int(y) + d + 1][:, manca] < buio).any(axis=0).mean() for y in Y) > .85:
                t = s.extend_to_x_range(int(sx), int(dx)); t.symbols = s.symbols; r = MultiStaff([t], []); print('Rigo allungato: era solo un pezzo')
        out.append(r)
    return out

def sbarre(im, xs, mezzo, u):
    """Le pause di piu' battute: una sbarra spessa e lunga sulla riga di mezzo. Torna [(inizio, fine)]; mezzo e' l'altezza della riga in ogni x."""
    g = im if im.ndim == 2 else im[:, :, 0]; r = int(1.5 * u); xs = np.asarray(xs, dtype=np.float32); mezzo = np.asarray(mezzo, dtype=np.float32)
    z = cv2.remap(g, np.tile(xs, (2 * r + 1, 1)), mezzo[None] + np.arange(-r, r + 1, dtype=np.float32)[:, None], cv2.INTER_LINEAR, borderValue=255)
    b = (z < .55 * float(np.percentile(z, 90))).astype(np.uint8); k = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((max(3, int(.4 * u)), int(5 * u)), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(k); out = []
    for x, y, w, h, _a in st[1:].tolist():
        if y <= r <= y + h and h < 1.6 * u and abs(y + h / 2 - r) < .45 * u: out.append((float(xs[x]), float(xs[x + w - 1])))  # una travatura sta fuori centro
    return sorted(out)

def contate(im, s):
    """Le sbarre su un rigo della pagina, che puo' essere storto."""
    u = float(s.average_unit_size); X = [float(p.x) for p in s.grid]; xs = np.arange(max(0, int(X[0])), min(im.shape[1], int(X[-1])))
    return sbarre(im, xs, np.interp(xs, X, [float(p.y[2]) for p in s.grid]), u) if len(xs) > 5 * u else []

CIFRE = str.maketrans('IlSOoZ', '115002')  # sopra una sbarra c'e' un numero: queste lettere sono cifre
def quante(L, im, a, z, alto, u):
    """Il numero scritto sopra una sbarra, a meta', letto col lettore delle sigle. None se non e' un numero da 2 in su."""
    g = im if im.ndim == 2 else im[:, :, 0]; c = (a + z) / 2; y1 = int(alto - .15 * u); y0 = max(0, int(alto - 5 * u)); x0 = max(0, int(c - 3 * u)); q = g[y0:max(y0, y1), x0:int(c + 3 * u)]
    if min(q.shape) < u: return None
    _, lab, st, _ = cv2.connectedComponentsWithStats((q < .6 * float(np.percentile(q, 90))).astype(np.uint8), connectivity=8)
    P = [(x, x + w, y, y + h, i) for i, (x, y, w, h, _a) in enumerate(st[1:].tolist(), 1) if 1.1 * u < h < 3.6 * u and .15 * u < w < 2.4 * u]
    if not P: return None
    k = [min(P, key=lambda p: abs((p[0] + p[1]) / 2 + x0 - c))]
    if abs((k[0][0] + k[0][1]) / 2 + x0 - c) > 1.6 * u: return None  # di lato: e' un'altra scritta
    for p in sorted(P, key=lambda p: abs(p[0] - k[0][0])):
        if p not in k and min(max(p[0] - r[1], r[0] - p[1]) for r in k) < .7 * u and abs(p[2] - k[0][2]) < .5 * u: k.append(p)
    a, z, su, giu = min(p[0] for p in k), max(p[1] for p in k), min(p[2] for p in k), max(p[3] for p in k); m = max(2, int(.28 * u))
    mio = cv2.dilate(np.isin(lab, [p[4] for p in k]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    t = L.libera(cv2.copyMakeBorder(np.where(mio, q, 255)[su:giu, a:z].astype(np.uint8), m, m, m, m, cv2.BORDER_CONSTANT, value=255)).translate(CIFRE)
    return int(t) if re.fullmatch(r'[1-9]\d?', t) and int(t) > 1 else None

def scarta(im, righi):
    """Via i righi senza musica: il titolo scritto sul primo rigo, come si usa nei fake book, e quelli rimasti in bianco.
    Letti lo stesso, diventano battute di pausa inventate e l'anacrusi non e' piu' la prima."""
    S = [r.staffs[0] for r in righi]; note = [sum(type(x).__name__ == 'Note' for x in s.symbols) for s in S]; via = set(); poche = .25 * float(np.median(note))
    for i, s in enumerate(S):
        if note[i]: continue
        q = pieno(im, s)
        if (q > .15 or not s.symbols and q < .05) and not griglia(im, s) and not contate(im, s): via.add(i)
    # un titolo piu' piccolo: rigo in testa, senza chiave e quasi senza note (certe lettere lo sembrano), quando la chiave sta in quello dopo
    i = 0
    while i < len(S) - 1 and (i in via or note[i] <= poche):
        if i not in via and testata(im, S[i]) not in ('G', 'F', 'C') and testata(im, S[i + 1]) in ('G', 'F', 'C') and not contate(im, S[i]): via.add(i)
        i += 1
    if not via or len(via) == len(righi): return righi
    print('Scartati', len(via), 'righi senza musica'); return [r for i, r in enumerate(righi) if i not in via]

def inchiostro(im, ys):
    """Inizio del rigo e primi simboli, senza le righe. Misure in spazi del pentagramma, dal bordo del rigo."""
    g = im if im.ndim == 2 else im[:, :, 0]; H = g.shape[0]; y0, y1 = ys[0], ys[-1]; u = (y1 - y0) / 4
    b = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(5 * u) | 1, 18).astype(bool)
    righe = np.stack([b[max(0, int(y) - 3):int(y) + 4].any(axis=0) for y in ys]).sum(axis=0) >= 4
    v = np.where(np.convolve(righe[:int(7 * u) + 40], np.ones(8), 'valid') >= 7)[0]; x0 = int(v[0]) if len(v) else 0
    c = b[:, :x0 + int(11 * u)].copy(); fino = max(3, int(round(.36 * u)))
    for x in range(c.shape[1]):
        d = np.diff(np.concatenate([[0], b[:, x].astype(np.int8), [0]]))
        for a, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if e - a <= fino and min(abs((a + e - 1) / 2 - y) for y in ys) <= .32 * u: c[a:e, x] = False
    # stanghette in testa: colonne piene per tutta l'altezza
    f = b[int(y0) + 2:int(y1) - 1, :c.shape[1]].mean(axis=0) > .85; k = x0; spessa = False; fine = x0
    while k < x0 + 1.3 * u:
        if f[k]:
            j = k
            while j < len(f) and f[j]: j += 1
            if j - k > .75 * u: spessa = True
            elif j - k > .45 * u: pass  # potrebbe essere la barra della chiave di do
            else: c[:, k:j + 1] = False; fine = j + 1
            k = j
        k += 1
    su, giu = max(0, int(y0 - 2.6 * u)), min(H, int(y1 + 2.6 * u)); m = max(0, x0 - 3)
    n, _, st, _ = cv2.connectedComponentsWithStats(c[su:giu, m:].astype(np.uint8), connectivity=8); q = []
    for t in st[1:]:
        x, y, w, h, a = (int(z) for z in t); a0, a1 = y + su, y + h + su
        if a < .1 * u * u or a1 < y0 - .3 * u or a0 > y1 + .3 * u: continue
        q.append((x + m, x + m + w, a0, a1, a))
    q.sort(); gr = []
    for t in q:
        barra = gr and len(gr) == 1 and gr[0][3] - gr[0][2] > 3.7 * u and .4 * u < gr[0][1] - gr[0][0] < .8 * u and t[0] < gr[0][1] + .7 * u
        if gr and (t[0] < gr[-1][1] + .3 * u or barra):  # la chiave di do ha la barra staccata
            p = gr[-1]; gr[-1] = [p[0], max(p[1], t[1]), min(p[2], t[2]), max(p[3], t[3]), p[4] + t[4]]
        else: gr.append(list(t))
    while len(gr) > 1 and gr[0][1] - gr[0][0] < .32 * u: gr.pop(0)  # resti di stanghetta
    return dict(x0=x0, u=u, y0=y0, c=c, gr=gr, spessa=spessa, fine=fine)

def stampata(k):
    """'G', 'F' o 'C' se in testa c'e' quella chiave, '' se non c'e' nessuna chiave, None se non e' chiaro."""
    u = k['u']
    if not k['gr']: return ''
    a, b, s, g, ink = k['gr'][0]; x = (a - k['x0']) / u; w = (b - a) / u; s = (s - k['y0']) / u; g = (g - k['y0']) / u; ink /= u * u
    if x > 2: return ''
    if k['spessa'] and w < 2.2: return ''
    if g - s >= 5.6 and s < -.5 and g > 4.5 and 1.7 <= w <= 4.6: return 'G'      # sporge sopra e sotto; piu' larga e' un gruppo di note
    if 2 <= w <= 3.4 and -.6 <= s <= .7 and 2.2 <= g <= 3.5 and ink >= 1.6: return 'F'  # solo la meta' di sopra
    if 2.1 <= w <= 3.2 and 3.5 <= g - s <= 4.8 and ink >= 4: return 'C'   # alta un rigo, tanto inchiostro
    if w < 1.75 or w > 3.4 and g - s <= 5.4 and x < 1.9 and ink < 2.1 * w: return ''  # nota sola, o note unite da una travatura
    return None

def possibile(k, c):
    """Il primo simbolo potrebbe almeno essere la chiave c? Serve quando la forma non e' chiara."""
    a, b, s, g, _ = k['gr'][0]; s = (s - k['y0']) / k['u']; g = (g - k['y0']) / k['u']
    return {'G': g - s > 5.4, 'F': g < 4 and s < 1.2, 'C': 3.3 < g - s < 5}[c[5]]

def melodia(r):
    """Ci sono note vere? Le barrette ritmiche e le battute vuote il lettore le scrive tutte come un Si."""
    return any(s.rhythm.startswith('note') and s.pitch[:2] != 'B4' for s in r)

def interi(gr, u):
    """Un bemolle stampato sottile si spezza in due: i pezzi vicini, che insieme fanno un segno solo, li riunisco."""
    out = []
    for t in gr:
        p = out[-1] if out else None
        if p and t[0] - p[1] < .6 * u and t[1] - p[0] < 1.25 * u: out[-1] = [p[0], t[1], min(p[2], t[2]), max(p[3], t[3]), p[4] + t[4]]
        else: out.append(list(t))
    return out

def ritaglia(im, k, armatura):
    """La chiave con la sua armatura, fino al primo spazio vuoto dopo gli accidenti."""
    u = k['u']; a, e = k['gr'][0][:2]
    if e - a > 3.6 * u:  # attaccata al simbolo dopo (scrittura a mano): taglio dove c'e' meno inchiostro
        col = k['c'][int(k['y0'] - 2 * u):int(k['y0'] + 6 * u), a + int(2 * u):a + int(3.6 * u)].sum(axis=0)
        return im[:, min(k['x0'], a):a + int(2 * u) + int(col.argmin())].copy(), (k['y0'], k['y0'] + 4 * u)
    if armatura:
        dopo = interi([t for t in k['gr'] if t[0] >= e - 1], u)
        if dopo and dopo[0][0] < e + 1.6 * u: e = max(e, int(dopo[0][0] + (.86 * abs(armatura) - .1) * u))
        pieno = k['c'][int(k['y0'] - 2 * u):int(k['y0'] + 6 * u)].any(axis=0)
        while e < len(pieno) - 1 and pieno[e]: e += 1
        # segni piu' larghi del solito: ne ho presi tutti?
        presi = sum(max(1, round((min(t[1], e) - t[0]) / u / 1.1)) for t in dopo if t[0] < e)
        for t in dopo:
            if t[0] < e - 1:
                while presi < abs(armatura) and t[1] - e > .5 * u:  # due segni quasi attaccati fanno un gruppo solo: prendo anche il prossimo
                    e = min(t[1], e + int(.6 * u)); presi += 1
                    while e < t[1] and pieno[e]: e += 1
                continue
            if presi >= abs(armatura) or t[0] - e > .9 * u or t[1] - t[0] > 1.5 * u: break
            e = t[1]; presi += 1
    return im[:, min(k['x0'], a):e + max(2, int(.35 * u))].copy(), (k['y0'], k['y0'] + 4 * u)

def grandi(k): return [t for t in k['gr'] if t[3] - t[2] > .7 * k['u']]  # senza i resti di riga

def comincia(k, ref):
    """Un'armatura parte sempre dal fa diesis o dal si bemolle: il primo segno e' all'altezza giusta?"""
    u = k['u']; a, b = grandi(k)[0][:2]; m = centro(ref); mezzo = k['y0'] + 2 * u
    r = np.where(k['c'][int(max(0, k['y0'] - 2.6 * u)):int(k['y0'] + 6.6 * u), a:min(b, a + int(.75 * u))].any(axis=1))[0]
    if not len(r): return False
    s, g = (r[0] + int(max(0, k['y0'] - 2.6 * u)) - mezzo) / u, (r[-1] + int(max(0, k['y0'] - 2.6 * u)) - mezzo) / u
    fa, si = (-((nota - m + 2) % 7 - 2) / 2 for nota in (3, 6))  # il gradino tra il secondo spazio in basso e la riga in cima
    # diesis e bequadri stanno a cavallo della riga, il bemolle ha la pancia sulla riga e il gambo sopra
    return g - s > 2.1 and min(abs((s + g) / 2 - fa), abs((s + g) / 2 - si)) < .45 or 1.7 < g - s < 3.4 and abs(g - .6 - si) < .45

def accidenti(k):
    """In testa ci sono diesis o bemolli staccati da ogni nota? Allora e' un'armatura nuova, stampata senza chiave."""
    u = k['u']; n = 0; q = grandi(k); fine = 0
    for a, b, s, g, ink in q:
        w, h = (b - a) / u, (g - s) / u
        if not (.45 <= w <= 7.5 and 1.7 <= h <= 5 and ink / u / u < 1.5 * w + .4) or n and a - fine > .8 * u: break
        # una nota ha il gambo, alto almeno 3 spazi in una colonna sola
        pezzo = k['c'][int(s):int(g), a:b]
        if pezzo.size and pezzo.mean(axis=0).max() * h > 2.95: break
        n += 1; fine = b
    return n > 0 and (n == len(q) or q[n][0] - fine > .75 * u)

def gambi(k, t):
    """Quanti tratti verticali ci sono in questo gruppo: due per ogni bequadro, uno solo per una nota."""
    pezzo = k['c'][int(t[2]):int(t[3]), t[0]:t[1]]; alti = np.array([max((len(x) for x in ''.join('#' if v else ' ' for v in col).split()), default=0) for col in pezzo.T]) > 1.3 * k['u']
    return int((np.diff(np.concatenate([[0], alti.astype(np.int8)])) == 1).sum())

def incolla(im, k, campione):
    """Mette davanti al rigo la chiave ritagliata, e dice come tornare alle coordinate di prima."""
    pezzo, r = campione; H, W = im.shape[:2]; y0, y1 = k['y0'], k['y0'] + 4 * k['u']
    z0 = (y1 - y0) / (r[1] - r[0]); w = max(8, int(pezzo.shape[1] * z0)); bianco = 255 if im.ndim == 2 else (255, 255, 255)
    p = cv2.warpAffine(pezzo, np.float32([[z0, 0, 0], [0, z0, y0 - r[0] * z0]]), (w, H), borderValue=bianco, flags=cv2.INTER_AREA if z0 < 1 else cv2.INTER_LINEAR)
    # la carta di una foto non e' bianca: stesso fondo a sinistra e a destra
    p = np.clip(p.astype(np.float32) * (np.percentile(im[int(y0):int(y1)], 80) / max(1, np.percentile(p[int(y0):int(y1)], 80))), 0, 255).astype(im.dtype)
    # il segno di ritornello confonde la lettura: lo taglio via e lo rimetto io dopo
    x0 = (k['gr'][0][1] + 1 if k['gr'] and k['gr'][0][1] - k['gr'][0][0] < 2.4 * k['u'] else k['x0']) if k['spessa'] else max(k['fine'], int(grandi(k)[0][0] - k['u'])) if grandi(k) else k['fine']  # via il vuoto davanti
    unito = np.concatenate([p, im[:, x0:]], axis=1)
    if unito.shape[1] < W: unito = np.concatenate([unito, np.full_like(im, 255)[:, :W - unito.shape[1]]], axis=1)
    z = W / unito.shape[1]
    out = np.full_like(im, 255); h = int(H * z); dy = (H - h) // 2
    out[dy:dy + h] = cv2.resize(unito, (W, h), interpolation=cv2.INTER_AREA)
    return out, lambda x, y: (x / z - w + x0, (y - dy) / z), lambda y: y * z + dy

def suona(s): return s.rhythm.startswith(('note', 'rest', 'measureRest'))
def prima(r, che): return next((s.rhythm for s in r if s.rhythm.startswith(che)), None)

def sposta(r, d):  # stessa posizione sul rigo, chiave diversa
    for s in r:
        if s.rhythm.startswith('clef'): s.rhythm = stato['chiave']
        elif d and s.rhythm.startswith('note') and len(s.pitch) >= 2 and s.pitch[0] in N:
            k = int(s.pitch[1:]) * 7 + N.index(s.pitch[0]) + d; s.pitch = N[k % 7] + str(k // 7)
    return [s for s in r if not s.rhythm.startswith('keySignature')]

def armatura(r, n):
    """Il rigo letto in Do con l'armatura di prima: vale per le note senza alterazione propria."""
    tocca = 'FCGDAEB'[:n] if n > 0 else 'BEADGCF'[:-n]; r = [s for s in r if not s.rhythm.startswith('keySignature')]
    for s in r:
        if s.rhythm.startswith('note') and s.pitch[:1] and s.pitch[0] in tocca and s.lift in ('_', '.', ''): s.lift = '#' if n > 0 else 'b'
    j = next((k + 1 for k, s in enumerate(r) if s.rhythm.startswith('clef')), 0); r.insert(j, EncodedSymbol('keySignature_' + str(n))); return r

def finte(r, im, ys):
    """Segna le stanghette che il lettore ha messo dove nell'immagine non c'e' niente di alto quanto il rigo."""
    bar, _, u = ripeti.segni(im, ys)
    for s in r:
        x = ripeti._x(s)
        if s.rhythm == 'barline' and x is not None and all(abs((p[0] + p[1]) / 2 - x) > 1.5 * u for p in bar): s.finta = True
    return r

def pause(voce):
    """La pausa da un quarto scritta a mano somiglia a un 4 o a una stanghetta: il lettore ci vede un metro senza numeratore
    o una battuta che finisce, e la battuta si spezza in due. Correggo solo se poi la battuta torna."""
    muro = lambda s: 'barline' in s.rhythm or 'repeat' in s.rhythm or s.rhythm == 'newline'
    muta = lambda s: s.rhythm.startswith('note') and len(s.pitch) != 2  # vista, ma senza altezza
    def durata(q, tutte=True):
        return sum((s.get_duration().fraction for i, s in enumerate(q) if s.rhythm.startswith(('note', 'rest')) and not (i and q[i - 1].rhythm == 'chord') and (tutte or not muta(s))), Fraction(0))
    def lato(i, d):  # dal punto i fino alla stanghetta
        while 0 <= i < len(voce) and not muro(voce[i]): i += d
        return i
    lunghe = []; i = 0
    while i < len(voce):
        j = lato(i, 1); q = durata(voce[i:j]); i = j + 1
        if q: lunghe.append(q)
    if not lunghe: return voce
    m, n = Counter(lunghe).most_common(1)[0]; quarto = Fraction(1, 4)
    if n < max(4, .3 * len(lunghe)) or m <= quarto: return voce  # non so quanto e' lunga una battuta
    def prova(da, a, buco):  # la battuta torna, con la pausa o senza, magari buttando una nota senza altezza?
        for tutte in (True, False):
            for extra in (quarto, 0):
                if durata(voce[da:buco] + voce[a:lato(a, 1)], tutte) + extra == m: return extra, tutte
    i = messe = unite = 0
    while i < len(voce):
        s = voce[i]; k = None; metro = s.rhythm.startswith('timeSignature/')
        if metro and i and (suona(voce[i - 1]) or voce[i - 1].rhythm == 'barline'): k = i - (voce[i - 1].rhythm == 'barline')
        elif getattr(s, 'finta', False) and not (i + 1 < len(voce) and voce[i + 1].rhythm.startswith('timeSignature/')): k = i
        if k and suona(voce[k - 1]):
            da = lato(k - 1, -1) + 1; a = i + 1; e = prova(da, a, k)
            if e and (e[0] or not metro) and any(suona(q) for q in voce[a:lato(a, 1)]):
                dopo = voce[a:lato(a, 1)]; tieni = lambda q: [x for x in q if e[1] or not muta(x)]
                pausa = [EncodedSymbol('rest_4', empty, empty, empty, empty, 'upper', s.coordinates)] if e[0] else []
                prima = tieni(voce[da:k]); voce[da:a + len(dopo)] = prima + pausa + tieni(dopo); i = da + len(prima); messe += bool(pausa); unite += not pausa
        i += 1
    if messe or unite: print('Pause da un quarto ritrovate:', messe, 'battute ricucite:', unite)
    return voce

def metri(voce):
    """Un metro senza il numero di sopra spesso e' una pausa o una nota letta male, e cambia la lunghezza a tutta la pagina.
    Dopo il primo resta solo se le battute prima e dopo sono almeno due, uguali tra loro, e le due lunghezze sono diverse."""
    def battute(da):
        out = [0.]
        for s in voce[da:]:
            if s.rhythm.startswith('timeSignature'): break
            if 'barline' in s.rhythm or 'repeat' in s.rhythm: out.append(0.)
            elif s.rhythm.startswith(('note', 'rest')): out[-1] += float(s.get_duration().fraction)
        return [x for x in out if x > 0]
    out, prec, visto = [], None, False
    for i, s in enumerate(voce):
        if s.rhythm.startswith('timeSignature'):
            q = battute(i + 1); m = float(np.median(q)) if q else None
            sicuro = len(q) > 1 and sum(abs(x - m) < .01 for x in q) >= max(2, .6 * len(q))
            if visto and s.rhythm.startswith('timeSignature/') and not (sicuro and prec and abs(m - prec) > .01): continue
            visto = True; prec = m if sicuro or '/' in s.rhythm and not s.rhythm.startswith('timeSignature/') else None
        out.append(s)
    return out

def accendi_numeri(SP, lettore=None):
    """homr legge i metri (3/4, 4/4) e le battute di pausa contate con un modello a parte, ma lo apre solo se trova il file su disco.
    Nel browser i modelli passano dalla rete e il file non c'e' mai: senza dire niente ogni metro restava senza numeratore, e valeva il primo."""
    import homr.number_recognition as NR
    def apri():
        if NR._reader is None: NR._reader = NR.NumberReader()
        return NR._reader
    NR._get_reader = apri; leggi = SP.read_numbers
    def numeri(im, simboli, staff):
        multi = [(s, s.rhythm, s.pitch, s.lift, s.articulation, s.slur) for s in simboli if re.fullmatch(r'rest_\d+m', s.rhythm)]
        try: r = leggi(im, simboli, staff)
        except Exception as e: print('Numeri saltati:', e); return simboli
        if not multi: return r
        N = {}
        if lettore:  # con certi caratteri homr non riconosce la cifra, o vede un 9 dove c'e' un 5: la leggo anch'io, sopra la sua sbarra, e vale la mia
            try:
                Y = np.median([p.y for p in staff.grid], axis=0); u = float(Y[4] - Y[0]) / 4; B = sbarre(im, np.arange(im.shape[1]), np.full(im.shape[1], Y[2]), u)
                if len(B) == len(multi): N = {i: quante(lettore(), im, *q, float(Y[0]), u) for i, q in enumerate(B)}
            except Exception as e: print('Pause contate saltate:', e)
        for i, (s, *era) in enumerate(multi):
            if N.get(i): _, s.pitch, s.lift, s.articulation, s.slur = era; s.rhythm = f'rest_{N[i]}m'; print('Pausa di', N[i], 'battute')
            elif s.rhythm == 'measureRest': s.rhythm, s.pitch, s.lift, s.articulation, s.slur = era  # nessun numero: una battuta sola e' peggio della stima del lettore
        return r
    SP.read_numbers = numeri

def installa(M, SP, pagina_sigle=None, lettore=None):  # lettore: funzione che apre il lettore delle sigle quando serve
    vero, leggi, immagine, togli = M.parse_staffs, SP.parse_staff_tromr, SP.parse_staff_image, V._fix_over_eager_tuplets
    accendi_numeri(SP, lettore); duerighi.scrittura()
    def rigo_immagine(debug, index, staff, image, regions, config, page_to_input_image=None):
        q = immagine(debug, index, staff, image, regions, config, page_to_input_image)
        if pagina_sigle is not None and q and any(staff is t for t in stato.get('primi', [])):  # solo il rigo piu' alto di ogni sistema
            pagina_sigle.rigo(image, staff, [float(b.center[0]) for b in staff.symbols if type(b).__name__ == 'BarLine'])
            pagina_sigle.dx, pagina_sigle.dy = page_to_input_image((0., 0.)); stato['scala'] = (page_to_input_image((1000., 0.))[0] - pagina_sigle.dx) / 1000
        if q and staff.is_grandstaff and duerighi.stato['acceso']:
            try: q = duerighi.controlla(q, solo(debug, index, staff, image, config))
            except Exception as e: print('Armature dei due righi saltate:', e)
        return q
    def solo(debug, index, staff, image, config):
        """Per leggere da solo uno dei due righi uniti, tutto o soltanto all'inizio."""
        due = staff.split() or (); regioni = SP.StaffRegions([r for s in stato['tutti'] for r in s]); pronti = {}
        def leggine(i, inizio):
            if i not in pronti: pronti[i] = SP.prepare_staff_image(debug, index, due[i], image, regions=regioni)[:2]
            im, s = pronti[i]
            if inizio: im = im.copy(); im[:, int(s.min_x + duerighi.INIZIO * s.average_unit_size):] = 255
            return leggi(staff_image=im, staff=s, config=config)
        return leggine
    def uno(staff_image, staff, config):
        r = chiave(staff_image, staff, config)
        if not stato['singoli'] or not r: return r
        try: terzine.segna(r, staff_image, [float(y) for y in staff.grid[0].y])
        except Exception as e: print('Ricerca dei 3 saltata:', e)
        try: finte(r, staff_image, [float(y) for y in staff.grid[0].y])
        except Exception as e: print('Stanghette finte saltate:', e)
        try: r = ripeti.spesse(list(r), staff_image, [float(y) for y in staff.grid[0].y])
        except Exception as e: print('Stanghette saltate:', e)
        try: r = ripeti.chiusa(list(r), staff_image, [float(y) for y in staff.grid[0].y])
        except Exception as e: print('Fine ritornello saltata:', e)
        try: r = ripeti.correggi(list(r), staff_image, [float(y) for y in staff.grid[0].y], stato['segni'])
        except Exception as e: print('Segni di ripetizione saltati:', e)
        try: return ripeti.vuote(list(r), staff_image, [float(y) for y in staff.grid[0].y], stato['segni'])
        except Exception as e: print('Battute vuote saltate:', e); return r
    def chiave(staff_image, staff, config):
        if not stato['singoli']: return leggi(staff_image=staff_image, staff=staff, config=config)
        i = stato['righi']; k = inchiostro(staff_image, [float(y) for y in staff.grid[0].y]); che = stampata(k); ref = stato['chiave']
        # se finora la chiave c'era solo in cima, un inizio poco chiaro e' una nota appiccicata, non una chiave nuova
        r = None; nudi = stato['nudi']
        if che is None and ref and nudi: che = ''
        elif che and ref and nudi:  # vedo una chiave ma il lettore ne legge un'altra: non era una chiave
            r = leggi(staff_image=staff_image, staff=staff, config=config); c = prima(r, 'clef')
            if c and c[5] != che: che, r = '', None
        stato['nudi'] = nudi + 1 if che == '' else 0 if che else nudi
        if che is None and ref:  # poco chiaro: se nemmeno somiglia a quella letta, non c'era
            r = leggi(staff_image=staff_image, staff=staff, config=config); c = prima(r, 'clef')
            if c and c != ref and not possibile(k, c): che = ''
        if che == '' and ref and stato['strana']:  # la chiave di questa mano non la riconosco: se il lettore ci vede dietro la stessa armatura, c'e'
            r = r or leggi(staff_image=staff_image, staff=staff, config=config)
            if prima(r, 'clef') == ref and stato['arm'] and prima(r, 'keySignature') == 'keySignature_' + str(stato['arm']): che = ref[5]
        if che == '' and ref in stato['campioni']:  # manca: si rilegge con l'ultima valida davanti
            nuova = accidenti(k) and comincia(k, ref); im, torna, va = incolla(staff_image, k, stato['campioni'][ref][1 if nuova else 0]); q = leggi(staff_image=im, staff=staff, config=config)
            if nuova and prima(q, 'keySignature') in (None, 'keySignature_0'):
                t = grandi(k)[0]
                if t[1] - t[0] > 1.6 * k['u'] and gambi(k, t) > 2: stato['arm'] = 0; stato['campioni'][ref] = (stato['campioni'][ref][1],) * 2; print('Rigo', i + 1, 'armatura annullata')  # piu' bequadri in fila
                else: nuova = False; im, torna, va = incolla(staff_image, k, stato['campioni'][ref][0]); q = leggi(staff_image=im, staff=staff, config=config)  # era l'alterazione della prima nota
            elif not nuova and prima(q, 'keySignature') not in (None, 'keySignature_0', 'keySignature_' + str(stato['arm'])) and grandi(k) and grandi(k)[0][1] - grandi(k)[0][0] < 7.5 * k['u'] and comincia(k, ref):
                # attaccata alla prima nota: vale se la vede uguale anche senza l'armatura vecchia davanti
                im2, torna2, va2 = incolla(staff_image, k, stato['campioni'][ref][1]); q2 = leggi(staff_image=im2, staff=staff, config=config)
                if prima(q2, 'clef') == ref and prima(q2, 'keySignature') == prima(q, 'keySignature'): nuova = True; im, torna, va, q = im2, torna2, va2, q2
            if prima(q, 'clef') == ref and any(map(suona, q)):
                for s in q:
                    if s.coordinates is not None:
                        v = np.asarray(s.coordinates, dtype=float).reshape(-1)
                        if len(v) >= 2: s.coordinates = torna(v[0], v[1])
                j = next(n for n, s in enumerate(q) if suona(s))
                q = [s for n, s in enumerate(q) if n >= j or 'barline' not in s.rhythm]
                if k['spessa'] and not prima(q, 'repeatStart'): q.insert(next(n for n, s in enumerate(q) if suona(s)), EncodedSymbol('repeatStart'))
                arm = prima(q, 'keySignature')
                if not nuova and stato['arm'] and arm in (None, 'keySignature_0'): q = armatura(q, stato['arm']); arm = prima(q, 'keySignature')  # incollata, ma non vista
                elif not nuova and stato['arm'] and arm != 'keySignature_' + str(stato['arm']) and not melodia(q): q = coerenza.cambia(q, int(arm.split('_')[1]), stato['arm'])  # barrette o battute vuote: non ci sono note a smentire quella di prima
                if nuova and arm not in (None, 'keySignature_0'):  # da qui in poi vale la nuova, chiave compresa
                    k2 = inchiostro(im, [va(float(y)) for y in staff.grid[0].y])
                    if stampata(k2) or k2['gr'] and k2['gr'][0][1] - k2['gr'][0][0] < 3.6 * k2['u']: stato['campioni'][ref] = (ritaglia(im, k2, int(arm.split('_')[1])), stato['campioni'][ref][1])
                    stato['arm'] = int(arm.split('_')[1]); print('Rigo', i + 1, 'armatura nuova:', arm)
                stato['righi'] += 1; stato['chiave'] = [s.rhythm for s in q if s.rhythm.startswith('clef')][-1]
                print('Rigo', i + 1, 'senza chiave: riletto con', ref); return q
        r = r if r is not None else leggi(staff_image=staff_image, staff=staff, config=config); c = prima(r, 'clef')
        if not r: return r
        if not ref and che != (c or ' ')[5:6] and not any(s.rhythm.startswith('note') for s in r):  # niente chiave e niente note: e' ancora il titolo
            print('Rigo', i + 1, 'senza musica: e\' il titolo'); return []
        if not ref and c and c != 'clef_G2' and che != c[5] and not (che != '' and c[5] != 'G' and possibile(k, c)):  # basso, do o ottava senza vederli: e' violino
            print('Prima chiave poco chiara:', c, 'diventa clef_G2'); stato['dubbi'].append(i); arm = [s for s in r if s.rhythm.startswith('keySignature')]
            stato['chiave'] = 'clef_G2'; r = sposta(r, centro('clef_G2') - centro(c)); r[1:1] = arm; c = 'clef_G2'
        stato['righi'] += 1
        # il primo rigo la chiave ce l'ha quasi sempre; se e' scritta strana e non la vedo, basta che dopo ci sia il metro o l'armatura
        if not ref and c and c[5] in 'GF' and (che is None or che == '' and k['gr'] and (prima(r, 'timeSignature') or prima(r, 'keySignature') not in (None, 'keySignature_0'))): che = c[5]; stato['strana'] = not stampata(k)
        if ref and c and c != ref and c[:7] == ref[:7]:  # stessa chiave ma un'ottava sotto o sopra: a meta' pagina non succede
            arm = prima(r, 'keySignature'); r = sposta(r, 0); c = ref; r[1:1] = [EncodedSymbol(arm)] if arm not in (None, 'keySignature_0') or not stato['arm'] else [EncodedSymbol('keySignature_' + str(stato['arm']))]
        if che and c and c[5] == che:  # stampata, e letta uguale: ci si fida, anche se cambia
            arm = prima(r, 'keySignature'); stato['campioni'][c] = (ritaglia(staff_image, k, int(arm.split('_')[1]) if arm else 0), ritaglia(staff_image, k, 0)); stato['arm'] = int(arm.split('_')[1]) if arm else 0
            if ref and c != ref: print('Rigo', i + 1, 'cambio di chiave vero:', c)
        elif (che == '' and ref) or c is None:  # non c'e' e non ho un campione: sposto con un calcolo
            giusta = stato['chiave'] = ref or 'clef_G2'
            if c and c != giusta: print('Rigo', i + 1, 'senza chiave: spostato a', giusta); stato['dubbi'].append(i); r = sposta(r, centro(giusta) - centro(c))
            if ref and stato['arm'] and prima(r, 'keySignature') in (None, 'keySignature_0'): r = armatura(r, stato['arm'])  # vale quella di prima
            return r
        elif c != ref and (ref or che == ''): print('Rigo', i + 1, 'chiave poco chiara:', c); stato['dubbi'].append(i)
        stato['chiave'] = [s.rhythm for s in r if s.rhythm.startswith('clef')][-1]
        return r
    def parse(debug, righi, image, *a, **k):
        try: righi = dividi(image, righi)
        except Exception as e: print('Righi non staccati:', e)
        try: righi = soloaccordi.togli(image, righi, lettore) if lettore else righi
        except Exception as e: print('Righi di accordi non cercati:', e)
        righi = separa(righi)
        stato['singoli'] = all(len(r.staffs) == 1 and not r.staffs[0].is_grandstaff for r in righi)
        if stato['singoli']: righi = scarta(image, allunga(image, righi))
        stato['tutti'] = [[MultiStaff([t], []) for t in (s.split() if s.is_grandstaff else None) or (s,)] for r in righi for s in r.staffs]
        stato['primi'] = [r.staffs[0] for r in righi]; print('Righi da leggere:', sum(len(r.staffs) for r in righi))
        if pagina_sigle is not None: pagina_sigle.nuova()
        return [metri(pause(v)) for v in vero(debug, righi, image, *a, **k)] if stato['singoli'] else vero(debug, righi, image, *a, **k)
    def terzine_giuste(accordi):
        if not stato['singoli']: return togli(accordi)
        try: return terzine.cura(accordi, togli, lettore() if lettore else None)
        except Exception as e: print('Terzine saltate:', e); return togli(accordi)
    V._fix_over_eager_tuplets = terzine_giuste
    def insieme(debug, righi, image, *a, **k):
        voci = parse(debug, righi, image, *a, **k)
        if not stato['singoli']: return voci
        for che in (coerenza.armature, coerenza.legature):
            try: voci = [che(v) for v in voci]
            except Exception as e: print('Controllo fra i righi saltato:', e)
        return voci
    M.parse_staffs, SP.parse_staff_tromr, SP.parse_staff_image = insieme, uno, rigo_immagine

def segna(xml):  # i righi incerti e i segni di ripetizione arrivano fino all'app
    xml = ripeti.segna(xml, stato['segni'])
    xml = re.sub(r'(<part id="[^"]*"><measure number="\d+">)(?!<print)', r'\1<print new-system="yes" />', xml)  # homr non segna l'inizio del primo rigo
    p = xml.split('<print new-system="yes" />')
    return p[0] + ''.join(('<print new-system="yes" data-dubbio="1" />' if n in stato['dubbi'] else '<print new-system="yes" />') + t for n, t in enumerate(p[1:]))
