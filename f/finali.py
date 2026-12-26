# Finali 1 e 2: la linea sopra il rigo che comincia con un gancio in giu', e accanto il numero. A mano homr non li vede quasi mai.
# Cerco l'angolo nella striscia sopra ogni rigo; il numero lo legge lo stesso lettore delle sigle.
import re, cv2, numpy as np
import sigle
VISTE = {1: '1lI|iJZ', 2: '2', 3: '3'}  # un 1 scritto con la base gli pare una Z o una I; un 2 lo vede sempre per 2
FINALE = r'<ending [^>]*/>|<ending [^>]*>.*?</ending>'

def numero(S, *ritagli):
    """Che cifra c'e' nel ritaglio, da sola o col suo punto, quanto e' sicura e quanto somiglia a un 2."""
    v = dict.fromkeys(VISTE, 0.)
    for q in ritagli:
        P = np.asarray(S.L.prob(q), dtype=np.float64)
        for n, cc in VISTE.items(): v[n] = max([v[n]] + [float(P[:, S.ix[c]].max()) for c in cc if c in S.ix])
    if len(ritagli) > 1:  # un 2 da solo pare una Z, cioe' un 1: col punto accanto si legge meglio, e se e' chiaro vale quello
        d = {n: max([0.] + [float(P[:, S.ix[c]].max()) for c in cc if c in S.ix]) for n, cc in VISTE.items()}
        if d[2] >= .5: v = d
    n = max(v, key=v.get); return n, v[n], v[2], max(float(P[:, S.ix[c]].max()) for c in 'ABCDEFG' if c in S.ix)

def angoli(b, u):
    """Ganci: (x, y della riga, fin dove scendono, e' l'inizio della riga?). In b il pentagramma di sopra e' gia' cancellato."""
    H, W = b.shape; k = lambda h, w: np.ones((max(1, int(h)), max(1, int(w))), np.uint8); out = []; g = max(3, .16 * u)
    vert = cv2.morphologyEx(cv2.dilate(b, k(1, g)), cv2.MORPH_OPEN, k(1.1 * u, 1)); oriz = cv2.morphologyEx(cv2.dilate(b, k(g, 1)), cv2.MORPH_OPEN, k(1, 1.5 * u))
    n, lab, st, _ = cv2.connectedComponentsWithStats(vert, connectivity=8); V = []
    for i in range(1, n):
        x, y, w, h, _a = (int(q) for q in st[i]); V.append((x, y, w, h, i))
    n, lo, so, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(oriz, cv2.MORPH_CLOSE, k(1, .5 * u)), connectivity=8)
    for i in range(1, n):
        x0, y0, w0, h0, _a = (int(q) for q in so[i])
        if w0 < 3.5 * u: continue
        m = lo[:, x0:x0 + w0] == i; riga = (m * np.arange(H)[:, None]).sum(axis=0) / np.maximum(1, m.sum(axis=0))
        for x, y, w, h, j in V:
            xs = np.where(lab[y:y + max(2, int(.5 * u)), x:x + w] == j)[1]; c = x + int(np.median(xs)); t = min(w0 - 1, max(0, c - x0)); q = riga[t]
            if not (x0 - 1.1 * u < c < x0 + w0 - 2 * u) or y > q + .7 * u or y < q - .8 * u or y + h < q + 1.1 * u or y + h > q + 7.5 * u: continue
            d = riga[t:t + int(4 * u)]
            if np.ptp(d) > .8 * u: continue  # curva: e' una legatura
            out.append((c, int(q), y + h, c < x0 + .7 * u, (x0 + w0 - c) / u))
    out.sort(); return [p for i, p in enumerate(out) if not i or p[0] - out[i - 1][0] > .3 * u or p[3] > out[i - 1][3]]

def cerca(S, f, u, sopra=None):
    """Finali in una striscia raddrizzata: x del gancio, numero, riquadro della cifra."""
    f = np.clip(f, 0, 255).astype(np.uint8); b = cv2.adaptiveThreshold(f, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(4 * u) | 1, 18); out = []; m = int(.3 * u); H, W = b.shape
    if sopra is not None: b[np.arange(H)[:, None] < sopra[None] + .3 * u] = 0  # l'ultima riga del pentagramma di prima
    for x, y, giu, inizio, lunga in angoli(b, u):
        if lunga < 5: continue  # la parentesi di una terzina, una travatura
        y0, y1, x0, x1 = max(0, int(y - .3 * u)), min(H, int(y + 4.6 * u)), max(0, int(x - .3 * u)), min(W, int(x + 4.5 * u)); z = b[y0:y1, x0:x1].copy()
        tolgo = cv2.morphologyEx(z, cv2.MORPH_OPEN, np.ones((1, int(2 * u)), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(z, cv2.MORPH_OPEN, np.ones((int(.8 * u), 1), np.uint8)), connectivity=8)
        for i in range(1, n):  # il gancio, non l'asta dell'1 li' accanto
            if st[i][0] <= .42 * u and st[i][3] > 1.1 * u or st[i][0] + st[i][2] < .45 * u: tolgo[lab == i] = 1
        z[cv2.dilate(tolgo, np.ones((3, 3), np.uint8)) > 0] = 0; z[:, :int(.3 * u)] = 0  # via riga e gancio: a mano la cifra li tocca
        n, lab, st, _ = cv2.connectedComponentsWithStats(z, connectivity=8); Q = sorted([int(v) for v in st[i]] + [i] for i in range(1, n))
        for a, s, w, h, _a, i in Q:  # la prima macchia grande come una cifra
            if not (a < 2.9 * u and s < 2.5 * u and .7 * u < h < 4 * u and .1 * u < w < 2 * u): continue
            if a <= int(.3 * u) + 1 and w < u: continue  # il resto di un segno tagliato dal gancio
            g = f[y0:y1, x0:x1]; mio = cv2.dilate((lab == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            punto = [q for q in Q if q[5] != i and a + .5 * w < q[0] < a + w + .9 * u and s + .45 * h < q[1] + q[3] / 2 < s + 1.35 * h and max(q[2], q[3]) < .75 * u and q[2] < 1.7 * q[3] and q[4] > .03 * u * u]
            def ritaglio(quali, fine):
                p = np.full((h + 2 * m, fine - a + 2 * m), 255, np.uint8); v = np.where(quali, g, 255)[max(0, s - m):s + h + m, max(0, a - m):fine + m]; p[max(0, m - s):max(0, m - s) + v.shape[0], max(0, m - a):max(0, m - a) + v.shape[1]] = v; return p
            R = [ritaglio(mio, a + w)]
            if punto: R.append(ritaglio(mio | (cv2.dilate((lab == punto[0][5]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0), punto[0][0] + punto[0][2]))
            c, v, due, altro = numero(S, *R)
            # col punto e in testa a una riga lunga e' un numero anche se si legge male; senza punto dev'essere chiaro
            v = max(v, .3) if punto and inizio and lunga > 8 and altro < .5 else v if punto or inizio and lunga > 8 and v > .7 and h > 1.4 * u else 0.
            out.append(dict(x=x, y=y, n=c, c=v, due=due, punto=bool(punto), inizio=inizio, lunga=lunga, r=(a + x0, a + x0 + w, s + y0, s + y0 + h))); break
    return out

def leggi(S, pag):
    R = sorted(pag.righe, key=lambda r: np.median(r['su']))
    for j, r in enumerate(R):
        u = r['u']; alto = 9 * u; r['finali'] = []
        if j: alto = min(alto, float(np.min(np.array(r['su']) - np.interp(r['x'], R[j - 1]['x'], R[j - 1]['giu']))) + u)
        if alto < 2 * u: continue
        f, x0 = sigle.fascia(pag.im, r['x'], r['su'], u, alto); X = np.arange(f.shape[1]) + x0
        sopra = np.interp(X, R[j - 1]['x'], R[j - 1]['giu']) - np.interp(X, r['x'], r['su']) + f.shape[0] if j else None
        r['finali'] = [dict(q, x=q['x'] + x0, vero=q['c'] > .25) for q in cerca(S, f, u, sopra)]
    prima = None
    for q in (q for r in R for q in r['finali'] if q['vero']):  # dopo un finale 1 non ne viene un altro: se somiglia anche a un 2, e' il 2
        if prima == 1 and q['n'] == 1 and q['due'] > .15: q['n'] = 2
        prima = q['n']
    return sum(q['vero'] for r in R for q in r['finali'])

def scrivi(xml, pag, scala):
    """Mette i finali nelle battute. Se ne ho visti, valgono al posto di quelli del lettore, che a mano ne inventa; se no i suoi valgono solo in coppia."""
    if not any(q['vero'] for r in pag.righe for q in r.get('finali', [])):
        return xml if {'1', '2'} <= set(re.findall(r'<ending number="(\d)', xml)) else re.sub(FINALE, '', xml)  # uno da solo se l'e' inventato
    xml = re.sub(FINALE, '', xml)
    fine = xml.find('</part>'); testa, coda = xml[:fine], xml[fine:]; pz = re.split(r'(<print new-system="yes"[^>]*/>)', testa); n = -1
    for i in range(2, len(pz), 2):
        n += 1; mis = re.split(r'(?=<measure )', pz[i]); vere = mis if i == len(pz) - 1 else mis[:-1]
        if n >= len(pag.righe): break
        if not vere: continue  # un rigo di sole stanghette
        r = pag.righe[n]; X = [[(int(a) - pag.dx) / scala for a in re.findall(r'imgpos: (-?\d+),', re.split(r'<backup>', m)[0])] for m in vere]
        C = sigle._confini(r, len(vere), [min(x) if x else None for x in X], [max(x) if x else None for x in X])
        for q in r.get('finali', []):
            if not q['vero']: continue
            # il gancio divide le note: quelle di prima stanno a sinistra, quelle del finale a destra. A pari merito, la stanghetta piu' vicina
            k = min(range(len(vere)), key=lambda k: (sum(a > q['x'] for m in X[:k] for a in m) + sum(a < q['x'] for m in X[k:] for a in m), abs(C[k] - q['x'])))
            p = vere[k].find('<note')
            if p >= 0: vere[k] = vere[k][:p] + f'<barline location="left"><ending number="{q["n"]}" type="start"/></barline>' + vere[k][p:]
        pz[i] = ''.join(vere if i == len(pz) - 1 else vere + mis[-1:])
    return ''.join(pz) + coda
