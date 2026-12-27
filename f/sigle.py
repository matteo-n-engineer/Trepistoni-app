# Sigle degli accordi sopra i righi. Il testo lo legge PP-OCRv6 (PaddlePaddle, Apache 2.0), ma qui sono ammesse
# solo combinazioni che sono accordi: cosi' una macchia o un titolo non diventano musica.
import cv2, numpy as np, math, re
ALT = ['b5', '#5', 'b9', '#9', '#11', 'b13']
PIU = ['7+4', '7+5', '7+9', '7+11', '7b9+4', 'Δ+4', 'Δ+11']  # c'e' chi il diesis lo scrive +
QUAL = ['', 'm', '-', 'min', 'mi', '+', 'aug', 'o', 'o7', 'dim', 'dim7', 'ø', 'ø7', '5', '6', '69', '6/9', 'add9', 'maj7', 'Maj7', 'ma7', 'M7', 'maj9', 'Δ', 'Δ7', 'Δ9',
        '7', '9', '11', '13', 'sus', 'sus4', 'sus2', '7sus', '7sus4', '9sus4', '13sus4', '7alt', '+7', '7+', 'aug7'] + \
       [m + s for m in ('m', '-', 'min', 'mi') for s in ('6', '7', '9', '11', '69', '7b5', '7(b5)', 'maj7', '(maj7)', 'Δ')] + \
       PIU + [d + a for d in ('7', '9', '13') for a in ALT] + ['7(' + a + ')' for a in ALT] + ['7' + a + c for a in ('b9', '#9') for c in ('b5', '#5', '#11', 'b13')]
RADICI = [r + a for r in 'ABCDEFG' for a in ('', 'b', '#')]
UGUALI = {'-': '-−–—', 'b': 'b♭', '#': '#♯', 'o': 'oO°º0', 'ø': 'øØ∅', 'Δ': 'Δ△∆', '+': '+', '(': '((', ')': '))'}

# a mano si somigliano: il 7 a uncino pare una T o una n, il bemolle un 6. Valgono, ma con una penalita' (logaritmo).
SIMILI = {'7': 'TnNYZz1?', 'b': '6BhDL', '9': 'qgP', '5': 'SsE', '6': 'bG', '#': 'H4', '-': '~_', 'm': 'wMnu', '1': 'lI|', 'j': 'iyg', 'a': 'uo', 'E': 'F', 'G': '6Cb', 'A': '4', 'B': '8', 'D': 'OP', 'C': 'c(', 'Δ': 'A4D'}

class Lettore:
    def __init__(self, sessione, caratteri):
        self.s = sessione; ix = dict(caratteri) if hasattr(caratteri, 'keys') else {c: i + 1 for i, c in reversed(list(enumerate(caratteri)))}  # 0 = vuoto
        usati = sorted({c for q in QUAL for c in q} | set('ABCDEFG#b/12.'))
        self.car = {c: [ix[x] for x in UGUALI.get(c, c) if x in ix] for c in usati}
        self.sim = {c: [ix[x] for x in SIMILI.get(c, '') if x in ix] for c in usati}
        self.min = {c: [ix[x] for x in (c, c.lower()) if x in ix] for c in 'ABCDEFG'}
        self.per = {i: c for c, i in ix.items() if len(c) == 1 and ord(c) < 128}
        self.tr = self._trie()
    def libera(self, im):
        """Quello che si legge senza nessuna grammatica: serve per le lettere delle sezioni e per i numeri."""
        k = self.prob(im).argmax(axis=1); return ''.join(self.per.get(int(c), '?') for i, c in enumerate(k) if c and (i == 0 or c != k[i - 1])).strip()
    def _trie(self):
        t = {}
        def metti(p):
            n = t
            for c in p: n = n.setdefault(c, {})
            n['$'] = True
        for r in RADICI:
            for q in QUAL: metti(r + q)
        return t
    def _segue(self, st):  # stato: (nodo, dopo la barra?)
        n, basso = st; out = []
        for c, m in n.items():
            if c != '$': out.append((c, (m, basso)))
        if '$' in n and not basso: out.append(('/', (self.bassi, True)))
        return out
    @property
    def bassi(self):
        if not hasattr(self, '_b'):
            self._b = {r: {'$': True, 'b': {'$': True}, '#': {'$': True}} for r in 'ABCDEFG'}
        return self._b
    def prob(self, im):
        h, w = im.shape[:2]; W = max(48, int(round(48 * w / h))); x = cv2.resize(im, (W, 48), interpolation=cv2.INTER_AREA if h > 48 else cv2.INTER_CUBIC)
        x = np.pad(x, ((0, 0), (0, max(0, 160 - W))), constant_values=255).astype(np.float32) / 127.5 - 1
        y = self.s.run(None, {self.s.get_inputs()[0].name: np.repeat(x[None, None], 3, axis=1)})[0][0]
        return y[:max(2, int(math.ceil(y.shape[0] * min(1, (W + 8) / x.shape[1]))))]
    def decifra(self, P, largo=14, solo_basso=False, tratti=0):
        """CTC con la grammatica: torna la sigla migliore e quanto perde, per lettera, rispetto alla lettura libera."""
        L = np.log(np.maximum(P, 1e-9)); libera = float(L.max(axis=1).sum()); C = {c: L[:, i].max(axis=1) for c, i in self.car.items() if i}
        for c, i in self.sim.items():
            if i and c in C: C[c] = np.maximum(C[c], L[:, i].max(axis=1) - 2)
        if solo_basso: C.update({c: L[:, i].max(axis=1) for c, i in self.min.items()})
        F = {'': (0.0, -1e9, (self.bassi if solo_basso else self.tr, solo_basso))}; add = np.logaddexp
        for t in range(len(L)):
            N = {}
            def su(s, pb, pn, st):
                a = N.get(s); N[s] = (add(a[0], pb), add(a[1], pn), st) if a else (pb, pn, st)
            for s, (pb, pn, st) in F.items():
                su(s, add(pb, pn) + L[t, 0], -1e9, st)
                if s: su(s, -1e9, pn + C[s[-1]][t], st)
                for c, st2 in self._segue(st):
                    if c not in C: continue
                    su(s + c, -1e9, (pb if s and s[-1] == c else add(pb, pn)) + C[c][t], st2)
            F = dict(sorted(N.items(), key=lambda k: -max(k[1][0], k[1][1]))[:largo])
        fin = [(float(add(a, b)) - .4 * (len(s) + 1) * max(0, tratti - len(s)), s) for s, (a, b, st) in F.items() if s and '$' in st[0]]
        self.pari = False
        if not fin: return None, -99.0
        fin.sort(reverse=True); v, s = fin[0]; pari = len(fin) > 1 and v - fin[1][0] < 1.2
        self.pari = pari; return s, (v - libera) / (len(s) + 1)

def tagliato(L, p):
    """Il cerchio e' una ø? Il taglio lascia due mezzelune vuote, una in alto a sinistra e una in basso a destra: torna in quante soglie su 5 si vedono."""
    P = L.prob(p); k = 96 / p.shape[0]; q = cv2.GaussianBlur(cv2.resize(p, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), (0, 0), 1).astype(np.float32)
    X = (P[:, L.car['o'] + L.car['ø']].sum(axis=1).argmax() + .5) * 16; lo, hi = np.percentile(q, 3), np.percentile(q, 85); n = 0  # dove il lettore vede il cerchio
    for s in (.35, .5, .62, .74, .84):
        c, g = cv2.findContours((q < lo + s * (hi - lo)).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); B = []
        for i, z in enumerate(c):
            if g[0][i][3] < 0 or cv2.contourArea(z) < 12: continue
            (x, y), lati, _ = cv2.minAreaRect(z)
            if abs(x - X) < 34: B.append((x, y, cv2.contourArea(z), min(lati) + 1, max(lati) + 1, g[0][i][3]))
        n += any(a[5] == b[5] and b[0] - a[0] > 1.5 and b[1] - a[1] > 1.5 and math.hypot(b[0] - a[0], b[1] - a[1]) < 1.15 * max(a[4], b[4]) + 3
                 and max(a[2], b[2]) < 4 * min(a[2], b[2]) and max(a[4], b[4]) > 1.25 * max(a[3], b[3]) for a in B for b in B)
    return n

def fascia(im, xs, tops, u, sopra):
    """La striscia sopra il rigo, raddrizzata: la riga 0 e' in alto, l'ultima tocca quasi il pentagramma."""
    x0, x1 = int(max(0, min(xs) - 2 * u)), int(min(im.shape[1] - 1, max(xs) + 2 * u)); X = np.arange(x0, x1, dtype=np.float32); T = np.interp(X, xs, tops).astype(np.float32)
    al = int(sopra); Y = np.arange(al, dtype=np.float32)[:, None] - al + T[None]
    return cv2.remap(im, np.repeat(X[None], al, axis=0), Y, cv2.INTER_LINEAR, borderValue=255), x0

def macchie(b, u):
    """Le macchie che possono essere lettere: riquadri x0, x1, y0, y1, da sinistra."""
    H, W = b.shape; n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8); q = []
    for i, (x, y, w, h, a) in enumerate(st[1:], 1):
        if a < .05 * u * u or w > 5 * u or h > 4.2 * u: continue
        if y + h >= H - 1 or y <= 1: continue  # note che spuntano dal rigo, gambi e teste del rigo di sopra
        if w > 1.5 * u and .3 * u < h < 1.3 * u and a < .38 * w * h: continue  # legature
        q.append([x, x + w, y, y + h, i])
    bordo = [i for i, (x, y, w, h, a) in enumerate(st) if i and (y + h >= H - 1 or y <= 1)]
    return sorted(q), lab, bordo

def stacca(q, lab, bordo, u):
    """Una lettera toccata da una nota alta (il suo bemolle, il gambo) fa macchia unica col rigo e si perderebbe: se sta in fila
    con le altre e sotto l'attacco e' sottile, si taglia alla base delle lettere."""
    L = [c for c in q if u < c[3] - c[2] < 2.4 * u and .5 * u < c[1] - c[0] < 2.4 * u]
    if len(L) < 3: return
    su, giu = (float(np.median([c[k] for c in L])) for k in (2, 3)); n = int(lab.max())
    for i in bordo:
        ys, xs = np.where(lab == i)
        if not len(ys) or abs(ys.min() - su) > .35 * u or ys.max() < giu + .5 * u: continue
        m = lab == i; y = min(range(int(giu - .1 * u), min(len(m), int(giu + .35 * u) + 1)), key=lambda y: (m[y].sum(), y))
        if not 0 < m[y].sum() < .45 * u: continue
        k, z, st, _ = cv2.connectedComponentsWithStats(m[:y].astype(np.uint8), connectivity=8)
        for j, (x, t, w, h, a) in enumerate(st[1:], 1):
            if .5 * u < w < 2.4 * u and abs(t - su) < .35 * u and abs(t + h - giu) < .4 * u and a > .2 * w * h:
                n += 1; lab[:y][z == j] = n; q.append([int(x), int(x + w), int(t), int(t + h), n])
    q.sort()

def cornici(q, lab, u):
    """Le lettere delle sezioni stanno in un riquadro stampato: (macchia della cornice, macchie che ci stanno dentro)."""
    out = []
    for c in q:
        x, z, y, g, i = c; w, h = z - x, g - y
        if not (1.5 * u < w < 4.8 * u and 1.5 * u < h < 4 * u): continue
        m = lab[y:g, x:z] == i; b = max(2, int(.3 * u))  # i quattro lati pieni, e in mezzo niente di attaccato
        lati = (m[:b].any(axis=0).mean(), m[-b:].any(axis=0).mean(), m[:, :b].any(axis=1).mean(), m[:, -b:].any(axis=1).mean())
        d = int(.5 * u)
        if min(lati) < .9 or m[d:-d, d:-d].mean() > .02: continue
        d = [k for k in q if k is not c and k[0] >= x and k[1] <= z and k[2] >= y and k[3] <= g]
        if d: out.append((c, d))
    return out

def arioso(p, k, a, s, m, u, passo, largo=1.0):
    """La stessa sigla con le lettere distanziate: un 7 appiccicato al bemolle cosi' si vede."""
    k = sorted(k); g = []
    for c in k:  # quello che sta uno sopra l'altro resta insieme
        if g and c[0] < g[-1][1] - .3 * min(c[1] - c[0], g[-1][1] - g[-1][0]): g[-1] = riq([g[-1], c])
        else: g.append(list(c[:4]))
    fondo = int(np.percentile(p, 90)); H = p.shape[0]; v = np.full((H, m), fondo, np.uint8); pz = [v]
    for c in g:
        q = np.full((H, c[1] - c[0] + 2), fondo, np.uint8); y0, y1 = max(0, c[2] - s + m - 1), min(H, c[3] - s + m + 1); x0 = max(0, c[0] - a + m - 1)
        z = p[y0:y1, x0:x0 + q.shape[1]]; hh = y1 - y0
        if hh > .3 * H: y0 += int(max(0, 1.6 * ((H - hh) / 2 - y0)))  # un 7 scritto da esponente torna in riga
        q[y0:y0 + hh, :z.shape[1]] = z; pz += [q, np.full((H, max(1, int(passo * u))), fondo, np.uint8)]
    o = np.hstack(pz + [v]); return o if largo == 1 else cv2.resize(o, None, fx=largo, fy=1)

def riq(g): return [min(c[0] for c in g), max(c[1] for c in g), min(c[2] for c in g), max(c[3] for c in g)]

def gruppi(q, u, largo=1.6):
    """Macchie vicine, larghe di manica: a mano le lettere di una sigla stanno anche lontane. Poi `scegli` taglia."""
    g = []
    for c in q:
        for k in g:
            r = riq(k)
            if c[0] - r[1] < largo * u and c[2] < r[3] + .45 * u and c[3] > r[2] - .45 * u: k.append(c); break
        else: g.append([c])
    return g

def buco(p):
    """Una A ha un buco in mezzo, un cappelletto ^ no."""
    q = cv2.resize(p, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC); _, b = cv2.threshold(q, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    c, h = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); return h is not None and any(k[3] >= 0 and cv2.contourArea(c[i]) > .004 * b.size for i, k in enumerate(h[0]))

def spezza(p, u):
    """Accordo sopra, basso sotto, divisi da una linea dritta o storta: due immagini, una per parte."""
    H, W = p.shape; b = cv2.adaptiveThreshold(p, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(4 * u) | 1, 18)
    S = cv2.HoughLinesP(b, 1, np.pi / 180, int(.8 * u), minLineLength=1.5 * u, maxLineGap=.25 * u)
    if S is None: return None
    best = None
    for x0, y0, x1, y1 in S.reshape(-1, 4):
        if x1 < x0: x0, y0, x1, y1 = x1, y1, x0, y0
        a = math.degrees(math.atan2(y0 - y1, x1 - x0)); l = math.hypot(x1 - x0, y1 - y0); my = (y0 + y1) / 2 / H
        if -8 <= a <= 62 and .25 < my < .8 and (best is None or l > best[0]): best = (l, x0, y0, x1, y1)
    if not best: return None
    _, x0, y0, x1, y1 = map(float, best); k = (y1 - y0) / max(1, x1 - x0); X, Y = np.meshgrid(np.arange(W), np.arange(H)); D = (Y - (y0 + k * (X - x0))) / math.hypot(1, k)
    sp = .3 * u; vicino = (X >= x0 - .4 * u) & (X <= x1 + .4 * u); out = []
    for parte in (D < 0, D > 0):
        q = p.copy(); q[~parte | (np.abs(D) < sp) & vicino] = 255; z = np.where(q < 140)
        if len(z[0]) < .3 * u * u: return None
        m = int(.25 * u); q = q[max(0, z[0].min() - m):z[0].max() + m, max(0, z[1].min() - m):z[1].max() + m]
        out.append(cv2.copyMakeBorder(q, m, m, m, m, cv2.BORDER_CONSTANT, value=255))
    return out

def leggi_fascia(L, im, xs, tops, u, sopra, eco=None, lettere=None):
    f, x0 = fascia(im, xs, tops, u, sopra); f = np.clip(f, 0, 255).astype(np.uint8)
    b = cv2.adaptiveThreshold(f, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(4 * u) | 1, 18); out = []
    m = int(.28 * u); P = cv2.copyMakeBorder(f, m, m, m, m, cv2.BORDER_REPLICATE)
    def pulito(k, a, z, s, g):
        """Il ritaglio senza le macchie degli altri: gambi, righe del pentagramma, sigle accanto."""
        p = P[s:g + 2 * m, a:z + 2 * m].copy(); l = lab[s:g + 2 * m, a:z + 2 * m]; mie = np.isin(l, [e[4] for e in k]); K = np.ones((3, 3), np.uint8)
        via = cv2.dilate((np.isin(l, bordo) & ~mie).astype(np.uint8), K, iterations=2) & ~cv2.dilate(mie.astype(np.uint8), K) & 1
        if via.any(): p[via > 0] = int(np.percentile(p, 90))
        return p
    def leggi(k):
        a, z, s, g = riq(k); t, c, pari = None, -99.0, False
        if .9 * u <= g - s <= 5.2 * u and .5 * u <= z - a <= 11 * u:
            p = pulito(k, a, z, s, g); n = sum(e[3] - e[2] > .5 * u or e[1] - e[0] > .35 * u for e in k)  # almeno tante lettere quante macchie
            t, c = L.decifra(L.prob(p), tratti=n); pari = L.pari
            if c < -.1 and len(k) > 1 and not (t and '/' in t):
                for passo, largo in ((.2, 1.2), (.35, 1.4)):
                    t2, c2 = L.decifra(L.prob(arioso(p, k, a, s, m, u, passo, largo)), tratti=n)
                    if c2 > c + .05: t, c, pari = t2, c2, L.pari
            if t == 'A' and not buco(p): t, c = None, -99.0
            if g - s > 2.1 * u and (c < -.4 or len(t or '') < 3):  # troppo alta per una sigla cosi' corta: forse c'e' il basso sotto
                due = spezza(p, u)
                if due:
                    (t1, c1), (t2, c2) = L.decifra(L.prob(due[0])), L.decifra(L.prob(due[1]), solo_basso=True)
                    if t1 and t2 and min(c1, c2) > (c if t and c > -.8 else -.8): t, c = t1 + '/' + t2, min(c1, c2)
        if t and re.match('[A-G][b#]?o', t):  # il lettore perde quasi sempre il taglio della ø
            n = tagliato(L, p)
            if n > 1: t = t.replace('o', 'ø', 1); pari = pari or n < 3
        if eco: eco(a + x0, z + x0, s, g, t, c, P[s:g + 2 * m, a:z + 2 * m])
        return [dict(x=a + x0, x1=z + x0, y=s, h=(g - s) / u, t=t, c=c, d=pari or c < -.25 or 'o7' in t)] if t and c > (-1.6 if len(k) > 1 and len(t) > 2 else -.8) else []  # se il taglio e' sbiadito non si vede: °7 va sempre confermato
    def scegli(k):
        """Tutto insieme se si legge bene, se no si taglia nel vuoto piu' largo e si tiene la lettura migliore."""
        t = leggi(k)
        if t and t[0]['c'] > -.35 or len(k) < 2: return t
        k = sorted(k)
        for resto, via in ((k[:-1], k[-1]), (k[1:], k[0])):  # il 3 di una terzina attaccato alla sigla
            if .8 * u < via[3] - via[2] < 2.2 * u and .4 * u < via[1] - via[0] < 1.6 * u and L.libera(pulito([via], *riq([via]))) == '3':
                d = leggi(resto)
                if d and d[0]['c'] > -.35: return d
        fine = np.maximum.accumulate([c[1] for c in k]); v = [k[i + 1][0] - fine[i] for i in range(len(k) - 1)]; i = int(np.argmax(v))
        if v[i] < .1 * u: return t
        d = scegli(k[:i + 1]) + scegli(k[i + 1:]); ink = sum(e[1] - e[0] for e in k)
        def tot(q):  # l'inchiostro lasciato fuori costa: se no "D" letta benissimo batterebbe "D7" letta bene
            preso = sum(e[1] - e[0] for e in k if any(s['x'] <= e[0] + x0 and e[1] + x0 <= s['x1'] for s in q))
            return sum((s['x1'] - s['x']) * (s['c'] + .8) for s in q) - .4 * (ink - preso)
        if len(d) == 1 and t and d[0]['c'] > -.1 and t[0]['c'] < -.5 and len(d[0]['t']) >= len(t[0]['t']): return d  # accanto c'e' un segno di coda, o altro che non e' una sigla
        if t and not (len(d) > 1 and min(x['c'] for x in d) > -.35): return t  # si divide solo in due sigle lette bene tutte e due
        return t if t and tot(t) >= tot(d) else d
    q, lab, bordo = macchie(b, u); stacca(q, lab, bordo, u); lab = np.pad(lab, m)
    for c, d in cornici(q, lab[m:, m:], u):
        a, z, s, g = riq(d); t = L.libera(pulito(d, a, z, s, g)); q = [k for k in q if k is not c and k not in d]
        if lettere is not None and re.fullmatch('[A-Z][0-9]?|[0-9]{1,3}', t): lettere.append(dict(x=c[0] + x0, x1=c[1] + x0, t=t))
    for k in gruppi(q, u): out += scegli(k)
    # due letture una sull'altra: la sigla e' una, quella piu' lunga. L'altra e' il numero di un finale, una corona o una scritta
    def sopra(s, t): return min(s['x1'], t['x1']) - max(s['x'], t['x']) > .6 * min(s['x1'] - s['x'], t['x1'] - t['x'])
    out = [s for i, s in enumerate(out) if not any(sopra(s, t) and (len(t['t']), t['c'], -j) > (len(s['t']), s['c'], -i) for j, t in enumerate(out) if j != i)]
    # le sigle di un rigo stanno in fila: una letta male, o una lettera sola, tutta fuori dalla fila e' un pezzo di titolo ("BRIDGE")
    sicure = [s for s in out if s['c'] > -.2 and len(s['t']) > 1]
    if len(sicure) > 2:
        su, giu = float(np.median([s['y'] for s in sicure])), float(np.median([s['y'] + s['h'] * u for s in sicure]))
        out = [s for s in out if s['c'] > -.4 and len(s['t']) > 1 or -(.6 * u if s['c'] > -.4 else 0) < min(giu - s['y'], s['y'] + s['h'] * u - su)]
    out = [s for s in out if s['t'] != 'C' or s['h'] * u < 2.4 * (s['x1'] - s['x'])]  # una parentesi pare una C, ma e' stretta
    for s in [s for s in out if s['t'] == 'C' and s['h'] * u > 1.7 * (s['x1'] - s['x'])]:  # "A7(b9)": la parentesi attaccata alla sigla
        p = [t for t in out if t is not s and -.6 * u < s['x'] - t['x1'] < .6 * u and t['x'] < s['x']]
        if p: p[0]['d'] = True; out.remove(s)
    return parole(sorted(out, key=lambda s: s['x']), u)

def parole(q, u):
    """Tre o piu' lettere sole attaccate sono una parola ("BRIDGE"), non accordi."""
    g = []
    for s in q:
        if g and len(s['t']) == 1 and len(g[-1][-1]['t']) == 1 and s['x'] - g[-1][-1]['x1'] < 2.3 * u: g[-1].append(s)
        else: g.append([s])
    return [s for k in g if len(k) < 3 for s in k]

def pagina_con_sigle(q):
    """Lettere di prova e macchie non fanno una pagina di accordi: ne servono almeno tre, su radici diverse."""
    return len(q) >= 3 and len({k['t'][:2] if k['t'][1:2] in ('b', '#') else k['t'][0] for k in q}) >= 2 and sum(len(k['t']) > 1 for k in q) >= max(2, .25 * len(q))

# ---- dal foglio alla battuta
KIND = {'': 'major', 'm': 'minor', '-': 'minor', 'min': 'minor', 'mi': 'minor', '+': 'augmented', 'aug': 'augmented', 'o': 'diminished', 'dim': 'diminished', 'o7': 'diminished-seventh', 'dim7': 'diminished-seventh',
        'ø': 'half-diminished', 'ø7': 'half-diminished', '7': 'dominant', '9': 'dominant-ninth', '11': 'dominant-11th', '13': 'dominant-13th', '6': 'major-sixth', '5': 'power', 'sus4': 'suspended-fourth', 'sus': 'suspended-fourth', 'sus2': 'suspended-second',
        'maj7': 'major-seventh', 'Maj7': 'major-seventh', 'ma7': 'major-seventh', 'M7': 'major-seventh', 'Δ': 'major-seventh', 'Δ7': 'major-seventh', 'm7': 'minor-seventh', '-7': 'minor-seventh', 'min7': 'minor-seventh', 'mi7': 'minor-seventh', 'm6': 'minor-sixth', '-6': 'minor-sixth'}
def armonia(t, off, dubbio, dove=None):
    basso = None
    if '/' in t[1:] and t.rsplit('/', 1)[1][:1] in tuple('ABCDEFG'): t, basso = t.rsplit('/', 1)
    def nota(tag, s): return f'<{tag}><{tag}-step>{s[0]}</{tag}-step>' + (f'<{tag}-alter>{ {"b": -1, "#": 1}[s[1]] }</{tag}-alter>' if len(s) > 1 else '') + f'</{tag}>'
    n = 2 if t[1:2] in ('b', '#') else 1; q = t[n:]
    k = KIND.get(q) or ('dominant' if q[:1] in ('7', '9', '1') else 'major-seventh' if q[:1] == 'Δ' else 'minor-seventh' if q[:1] in ('m', '-') and 'a' not in q else 'other')
    return '<harmony' + (' data-dubbio="1"' if dubbio else '') + (f' data-riq="{dove}"' if dove else '') + '>' + nota('root', t[:n]) + f'<kind text="{q}">{k}</kind>' + (nota('bass', basso) if basso else '') + (f'<offset>{off}</offset>' if off else '') + '</harmony>'

def stanghette(im, r):
    """Le stanghette cercate sull'immagine: alte quanto il rigo, senza testa attaccata. Servono quando quelle di homr non tornano."""
    g = im if im.ndim == 2 else im[:, :, 0]; u = r['u']; X = np.arange(int(r['x'][0]), int(r['x'][-1]), dtype=np.float32); n = int(round(6 * u))
    su, giu = (np.interp(X, r['x'], r[k]).astype(np.float32) for k in ('su', 'giu')); k = (np.arange(n, dtype=np.float32)[:, None] / u - 1) / 4  # un rigo raddrizzato, con uno spazio sopra e uno sotto
    f = cv2.remap(g, np.repeat(X[None], n, axis=0), su[None] + k * (giu - su)[None], cv2.INTER_LINEAR, borderValue=255).astype(np.uint8)
    b = cv2.dilate(cv2.adaptiveThreshold(f, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(5 * u) | 1, 18), np.ones((1, 3), np.uint8)); i = int(round(u))
    pieno = b[i:n - i].mean(axis=0) > .95; fuori = (b[:int(.6 * u)].mean(axis=0) > .8) | (b[n - int(.6 * u):].mean(axis=0) > .8); out = []; x = 0
    def testa(c):  # accanto al gambo c'e' una macchia piu' alta di una riga
        q = c.all(axis=1) if c.shape[1] else np.zeros(1, bool); return cv2.erode(q.astype(np.uint8)[:, None], np.ones((max(3, int(.4 * u)), 1), np.uint8), borderValue=0).any()
    w = max(2, int(.25 * u))
    while x < len(X):
        if not pieno[x]: x += 1; continue
        z = x
        while z < len(X) and pieno[z]: z += 1
        if z - x < .9 * u and not fuori[x:z].any() and not testa(b[:, max(0, x - w):x]) and not testa(b[:, z:z + w]): out.append(float(X[x] + X[z - 1]) / 2)
        x = z
    return out

class Pagina:
    def __init__(self): self.righe = []; self.im = None; self.dx = self.dy = 0.  # quanto bordo e' stato tolto dalla foto, a sinistra e in alto
    def nuova(self): self.__init__()
    def rigo(self, im, staff, bars):
        self.im = im; g = staff.grid; self.righe.append(dict(x=[float(p.x) for p in g], su=[float(p.y[0]) for p in g], giu=[float(p.y[-1]) for p in g], u=float(staff.average_unit_size), bar=sorted(bars))); self.righe[-1]['viste'] = stanghette(im, self.righe[-1])
    def leggi(self, L):
        tutte = []; ord_ = sorted(self.righe, key=lambda r: np.median(r['su']))
        for r in self.righe:
            j = ord_.index(r); u = r['u']; alto = 9 * u
            if j: p = ord_[j - 1]; vuoto = float(np.min(np.array(r['su']) - np.interp(r['x'], p['x'], p['giu']))); alto = min(alto, vuoto - (1.2 if vuoto > 5.5 * u else .2) * u)  # righi stretti: li' la sigla arriva quasi al rigo di sopra
            r['lettere'] = []; r['sigle'] = leggi_fascia(L, self.im, r['x'], r['su'], u, alto, lettere=r['lettere']) if alto > 1.5 * u else []; tutte += r['sigle']
            for s in r['sigle']:  # il riquadro sulla pagina, col margine che vede il lettore: serve a ritagliare le sigle corrette
                m = .28 * u; y = float(np.interp((s['x'] + s['x1']) / 2, r['x'], r['su'])) - int(alto) + s['y']; s['riq'] = (s['x'] - m, s['x1'] + m, y - m, y + s['h'] * u + m)
        if len(tutte) >= 6:  # una lettera sola molto piu' piccola delle altre sigle e' un 3 di terzina o una macchia
            alta = float(np.median([k['h'] for k in tutte]))
            for r in self.righe: r['sigle'] = [k for k in r['sigle'] if len(k['t']) > 1 or k['h'] > .62 * alta]
            tutte = [k for r in self.righe for k in r['sigle']]
        if not pagina_con_sigle(tutte):
            for r in self.righe: r['sigle'] = []
        return sum(len(r['sigle']) for r in self.righe)

def _divise(r, n, primi, ultimi, da='bar'):
    """Le stanghette viste in mezzo al rigo. Una doppia vale una."""
    u = r['u']; x0, x1 = r['x'][0], r['x'][-1]; B = []
    for b in r.get(da, ()):
        if b < x0 + 2.2 * u or b > x1 - 1.6 * u: continue
        if B and b - B[-1] < 1.6 * u: B[-1] = b
        else: B.append(b)
    if len(B) == n > 1 and B[0] < x0 + 15 * u and None not in primi and B[0] < primi[0] + .5 * u:
        # il ritornello che si apre subito dopo la chiave non divide due battute, se le altre stanghette vanno d'accordo con le note
        if all(primi[i] + 3 * u < b < ultimi[i + 1] for i, b in enumerate(B[1:])): B = B[1:]
    return B

def _tornano(r, n, primi, ultimi):
    """Le n-1 stanghette del rigo, se sono state viste proprio tutte: da homr o, se no, cercandole sull'immagine."""
    for da in ('bar', 'viste'):
        B = _divise(r, n, primi, ultimi, da); mie = mie if da == 'viste' else B
        if len(B) == n - 1 and all(any(abs(a - b) < .6 * r['u'] for b in B) for a in mie): return B  # sull'immagine se ne possono vedere di piu', non altre
    return None

def _daccordo(r, C):
    """homr e l'immagine vedono le stesse stanghette, e sono proprio quelle dei confini."""
    vicine = lambda L, c: any(abs(b - c) < .5 * r['u'] for b in L); dentro = [b for b in r['bar'] + r.get('viste', []) if C[0] + 2.2 * r['u'] < b < C[-1] - 1.6 * r['u']]
    return all(vicine(r['bar'], c) and vicine(r.get('viste', ()), c) for c in C[1:-1]) and all(any(abs(b - c) < 1.6 * r['u'] for c in C[1:-1]) for b in dentro)

def _confini(r, n, primi, ultimi):
    """Le n-1 stanghette tra le battute del rigo: quelle viste, o a meta' strada tra le note se non tornano."""
    u = r['u']; x0, x1 = r['x'][0], r['x'][-1]; B = _tornano(r, n, primi, ultimi)
    if B is not None: return [x0] + B + [x1]
    B = _divise(r, n, primi, ultimi)
    out = [x0]
    for i in range(n - 1):
        a = ultimi[i] if ultimi[i] is not None else out[-1]; z = primi[i + 1] if primi[i + 1] is not None else a + (x1 - a) / (n - i)
        c = [b for b in B if a - .8 * u <= b <= z + 1.5 * u and b > out[-1]]; out.append(c[-1] if c else max(out[-1] + u, (a + z) / 2))
    return out + [x1]

def _attacchi(m, x, div, unita, u=0):
    """Le note di una battuta: (x sulla pagina, tempo su cui comincia). Vuoto se le x non sono in ordine: allora non c'e' da fidarsi.
    Se pero' a essere fuori posto e' una nota sola, si toglie quella e valgono le altre."""
    out = []; t = 0
    for n in re.findall(r'<note.*?</note>', m.split('<backup>')[0], re.S):
        p = re.search(r'imgpos: (-?\d+),', n); d = re.search(r'<duration>(\d+)', n)
        if '<chord' in n or not d: continue
        if p: out.append((x(int(p[1])), t / div * unita / 4))
        t += int(d[1])
    def fila(q, passo=0): return all(b[0] - a[0] > passo for a, b in zip(q, q[1:]))
    if fila(out): return out
    prove = [q for q in (out[:i] + out[i + 1:] for i in range(len(out))) if len(q) > 1 and fila(q, .9 * u)]  # due teste non stanno piu' vicine di cosi'
    return prove[0] if len(prove) == 1 else []

def _sulla_nota(t, q, f, note, u, battiti=4):
    """Una sigla in fondo alla battuta spesso anticipa quella dopo, anche in levare: se e' scritta sopra una nota, vale il tempo di quella."""
    if not note or len(q) == battiti: return t  # una sigla per movimento: sono gia' a posto
    for i, s in enumerate(q):
        c = (s['x'] + s['x1']) / 2; x, quando = min(note, key=lambda n: min(abs(n[0] - c), abs(n[0] - s['x'] - .5 * u)))
        if f[i] < .68 and (not i or f[i] < .4 or quando < battiti - 1): continue  # prima conta solo l'ultimo movimento, e solo se la nota e' proprio sotto la sigla
        if min(abs(x - c), abs(x - s['x'] - .5 * u)) < (1.3 if f[i] >= .68 else .6) * u and quando > (t[i - 1] if i else 0): t = t[:i] + [quando] + t[i + 1:]
    return t

def _tempi(f, battiti, inizio=False):
    """Posizioni lungo la battuta (0-1) -> tempi. Una sigla sola sta sul primo, due in quattro stanno su primo e terzo.
    inizio: prima battuta del rigo, dove chiave e armatura spingono tutto a destra."""
    n = len(f)
    if n == 1: return [0 if f[0] < .45 else min(battiti - 1, round(f[0] * battiti))]
    if n == 2 and battiti == 4 and f[0] < .45 and f[1] - f[0] > .22 and f[1] < (.82 if inizio else .7): return [0, 2]
    if n == battiti: return list(range(n))
    t = []
    for i, x in enumerate(f):
        v = 0 if i == 0 and x < .3 else min(battiti - 1, max(0, round(x * (battiti + .4) - .25))); t.append(max(v, t[-1] + 1) if t else v)
    return t if t[-1] < battiti else [i * battiti / n for i in range(n)]

def scrivi(xml, pag, scala):
    """Mette le sigle nel MusicXML di homr, battuta per battuta, nella prima parte."""
    fine = xml.find('</part>'); testa, coda = xml[:fine], xml[fine:]; pz = re.split(r'(<print new-system="yes"[^>]*/>)', testa); div = 1; bat = (4, 4); n = -1
    for i in range(2, len(pz), 2):
        n += 1; seg = pz[i]; mis = re.split(r'(?=<measure )', seg); vere = mis if i == len(pz) - 1 else mis[:-1]
        if n >= len(pag.righe): break
        r = pag.righe[n]; X = [[(int(a) - pag.dx) / scala for a in re.findall(r'imgpos: (-?\d+),', re.split(r'<backup>', m)[0])] for m in vere]
        C = _confini(r, len(vere), [min(x) if x else None for x in X], [max(x) if x else None for x in X]); sez = {}
        for s in r.get('lettere', []):  # la lettera sta sopra la stanghetta dove comincia la sezione, o poco dopo
            if not vere: break
            c = (s['x'] + s['x1']) / 2; k = min(range(len(vere)), key=lambda k: abs(C[k] - c)); sez[k if abs(C[k] - c) < 4 * r['u'] else sum(b <= c for b in C[1:-1])] = s['t']
        for k, m in enumerate(vere):
            d = re.findall(r'<divisions>(\d+)', m); div = int(d[-1]) if d else div; t = re.findall(r'<beats>(\d+)</beats><beat-type>(\d+)', m); bat = tuple(map(int, t[-1])) if t else bat
            u = r['u']; q = [s for s in r['sigle'] if sum(c - .9 * u <= s['x'] or c - 1.6 * u <= s['x'] and s['x'] + s['x1'] > 2 * c for c in C[1:-1]) == k]  # a cavallo della stanghetta: sta dove ne cade la meta' piu' grande
            p = m.find('<note')
            if k in sez and p >= 0: m = vere[k] = m[:p] + f'<direction data-foto="1" placement="above"><direction-type><rehearsal>{sez[k]}</rehearsal></direction-type></direction>' + m[p:]
            if not q: continue
            note = _attacchi(m, lambda a: (a - pag.dx) / scala, div, bat[1], u); da = C[k]
            if k == 0 and note and note[0][1] == 0 and 'data-ripeti' not in m: da = max(da, min(note[0][0] - 1.5 * u, C[1] - 4 * u))  # chiave, armatura e metro non sono tempo: si conta dalla prima nota
            f = [max(0, min(1, (s['x'] - da) / max(1, C[k + 1] - da))) for s in q]
            tt = _sulla_nota(_tempi(f, bat[0], k == 0), q, f, note, u, bat[0]); p = m.find('<note')
            if p >= 0: vere[k] = m[:p] + ''.join(armonia(s['t'], int(round(b * 4 / bat[1] * div)), s['d'], ','.join(str(round(v * scala + d)) for v, d in zip(s['riq'], (pag.dx, pag.dx, pag.dy, pag.dy)))) for s, b in zip(q, tt)) + m[p:]
        pz[i] = ''.join(vere if i == len(pz) - 1 else vere + mis[-1:])
    return ''.join(pz) + coda

def riquadri(xml, pag, scala):
    """Scrive in ogni battuta della prima parte dove sta sulla foto: x0, x1, prima e ultima riga del rigo, spazio tra le righe."""
    fine = xml.find('</part>'); pz = re.split(r'(<print new-system="yes"[^>]*/>)', xml[:fine])
    if len(pz) // 2 != len(pag.righe): return xml  # righi e lettura non si corrispondono: meglio niente che un ritaglio sbagliato
    for n, r in enumerate(pag.righe):
        i = 2 * n + 2; mis = re.split(r'(?=<measure )', pz[i]); vere = mis if i == len(pz) - 1 else mis[:-1]
        if not vere: continue  # rigo senza note: homr lo lascia dentro la prima battuta del rigo dopo, che prende il riquadro di quello
        X = [[(int(a) - pag.dx) / scala for a in re.findall(r'imgpos: (-?\d+),', re.split(r'<backup>', m)[0])] for m in vere]
        C = _confini(r, len(vere), [min(x) if x else None for x in X], [max(x) if x else None for x in X])
        def segna(k, attr):
            if k: vere[k] = vere[k].replace('<measure ', '<measure' + attr + ' ', 1)
            else:  # la prima battuta del rigo comincia prima del <print>
                h = next(h for h in range(i - 2, -1, -2) if '<measure ' in pz[h])  # piu' indietro, se in mezzo ci sono righi senza note
                j = pz[h].rfind('<measure '); pz[h] = pz[h][:j] + '<measure' + attr + pz[h][j + 8:]
        def dove(a, z):
            q = [a, *[x for x in r['x'] if a < x < z], z]
            return ','.join(str(round(v * scala + d, 1)) for v, d in ((a, pag.dx), (z, pag.dx), (float(np.min(np.interp(q, r['x'], r['su']))), pag.dy), (float(np.max(np.interp(q, r['x'], r['giu']))), pag.dy), (r['u'], 0)))
        segna(0, f' data-rigo="{dove(r["x"][0], r["x"][-1])}"')  # il rigo intero vale anche se le stanghette sono sbagliate
        # note fuori dal loro riquadro: le stanghette del rigo sono state indovinate male, e l'esempio sarebbe sbagliato.
        # Se pero' le stanghette si sono viste tutte, a sbagliare e' la x di qualche nota (homr la stima): basta che di quasi tutte le battute almeno meta' stia dentro
        stretta = lambda k: C[k + 1] - C[k] < 2 * r['u']; dentro = lambda k, x: C[k] - r['u'] <= x <= C[k + 1] + r['u']
        viste = _tornano(r, len(vere), [min(x) if x else None for x in X], [max(x) if x else None for x in X]) is not None
        fuori = [len(x) for k, x in enumerate(X) if x and 2 * sum(dentro(k, v) for v in x) < len(x)]
        if viste and all(n == 1 for n in fuori) and len(fuori) * 3 <= len(X) or _daccordo(r, C): pass
        elif any(x and (stretta(k) or min(x) < C[k] - r['u'] or max(x) > C[k + 1] + r['u']) for k, x in enumerate(X)): stretta = lambda k: True
        for k in range(len(vere)):
            if stretta(k): continue  # anche la doppia stanghetta in fondo al rigo
            segna(k, f' data-riq="{dove(C[k], C[k + 1])}"')
        pz[i] = ''.join(vere if i == len(pz) - 1 else vere + mis[-1:])
    return ''.join(pz) + xml[fine:]
