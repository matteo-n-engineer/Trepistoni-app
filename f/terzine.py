# Terzine. homr le toglie da ogni battuta piu' corta delle altre, perche' ne vede troppe; a mano pero' una battuta e' corta anche
# per una pausa persa o perche' delle tre note ne ha riconosciute due. Qui decido con la durata della battuta e col 3 scritto sul foglio,
# letto dallo stesso lettore delle sigle.
import cv2, numpy as np
from collections import Counter
from fractions import Fraction

def cerca(im, ys):
    """I segni grandi come un 3, appena sopra o sotto il rigo: x al centro e ritaglio pulito. A leggerli si pensa dopo, solo se serve."""
    g = im if im.ndim == 2 else im[:, :, 0]; u = (ys[-1] - ys[0]) / 4; out = []; m = max(3, int(.35 * u))
    b = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(5 * u) | 1, 18)
    _, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    for i, (x, y, w, h, a) in enumerate(st[1:], 1):
        c = y + h / 2
        if not (.7 * u <= h <= 2.4 * u and .4 * u <= w <= 2 * u and a > .12 * u * u) or not (ys[0] - 4.5 * u < c < ys[0] - .3 * u or ys[-1] + .3 * u < c < ys[-1] + 4 * u): continue
        r = np.full((h + 2 * m, w + 2 * m), 255, np.uint8); mio = cv2.dilate((lab[y:y + h, x:x + w] == i).astype(np.uint8), np.ones((3, 3), np.uint8))
        r[m:m + h, m:m + w] = np.where(mio > 0, g[y:y + h, x:x + w], 255); out.append([x + w / 2, r, None])  # e in fondo: ha la parentesi ai due lati?
        def tratto(p, q):
            z = b[max(0, int(c - .7 * u)):int(c + .7 * u), max(0, int(p)):max(0, int(q))]; return z.any(axis=0).mean() if z.size else 0
        out[-1].append(min(tratto(x - 2 * u, x - .4 * u), tratto(x + w + .4 * u, x + w + 2 * u)) > .4)
    return out, u

def segna(r, im, ys):
    """Lascia a ogni nota del rigo la sua x e i possibili 3."""
    c, u = cerca(im, ys)
    for s in r:
        if s.coordinates is not None and s.rhythm.startswith(('note', 'rest')): s.posto = (float(np.asarray(s.coordinates).reshape(-1)[0]), u, c)

def tre(posti, lettore):
    """I 3 letti sopra o sotto queste note: x, in spazi del rigo, e se hanno la parentesi."""
    if not posti or lettore is None: return []
    u, c = posti[0][1:]; a, e = min(p[0] for p in posti) - 2 * u, max(p[0] for p in posti) + 2 * u
    for t in c:
        if t[2] is None and a <= t[0] <= e: t[2] = float(lettore.prob(t[1])[:, lettore.car['3']].max())
    return [(t[0] / u, t[3]) for t in c if t[2] and t[2] > .6 and a <= t[0] <= e]

def cura(accordi, homr, lettore=None):
    """Una battuta che non torna si corregge se c'e' un modo solo di farla tornare. Senza un 3 sul foglio tocco solo le terzine lette a meta'."""
    muro = lambda a: 'barline' in a[0].rhythm or 'repeat' in a[0].rhythm
    def dura(a): return min((x for x in (s.get_duration().fraction for s in a if s.rhythm.startswith(('note', 'rest'))) if x > 0), default=Fraction(0))
    battute = [[]]
    for a in accordi:
        battute[-1].append(a)
        if muro(a): battute.append([])
    lunghe = [x for x in (sum(map(dura, b), Fraction(0)) for b in battute) if x]; vecchie = homr(accordi)
    if not lunghe: return vecchie
    m, n = Counter(lunghe).most_common(1)[0]
    if n < max(4, .3 * len(lunghe)): return vecchie  # non so quanto e' lunga una battuta
    out, i, fatte, salve = [], 0, 0, 0
    for b in battute:
        vecchia = vecchie[i:i + len(b)]; i += len(b); tot = sum(map(dura, b), Fraction(0)); suoni = [k for k, a in enumerate(b) if dura(a)]
        if tot == m or len(suoni) < 3: out += vecchia; continue
        q = [[s.remove_tuplet() for s in a] for a in b]; d = {k: dura(q[k]) for k in suoni}; intero = sum(d.values(), Fraction(0))
        terz = {k for k in suoni if dura(b[k]) != d[k]}; x = {k: getattr(b[k][0], 'posto', None) for k in suoni}
        visti = tre([p for p in x.values() if p], lettore); gruppi = [suoni[j:j + 3] for j in range(len(suoni) - 2)]
        intere = [t for t in gruppi if set(t) <= terz and len({d[k] for k in t}) == 1]; modi = []
        for t in gruppi:
            p = [x[k] for k in t]; lontano, par = min(((abs(sum(z[0] / z[1] for z in p) / 3 - v), par) for v, par in visti), default=(99, 0)) if all(p) else (99, 0)
            if not b[t[1]][0].rhythm.startswith('note') or intere and t not in intere or lontano > 4 and not terz & set(t): continue
            prima = sum((d[k] for k in suoni[:suoni.index(t[0])]), Fraction(0))
            valori = {d[k] for k in t}
            if par and lontano <= 1.2 and terz == set(t) and len(valori) == 1: valori |= {2 * v for v in valori}  # tre quarti letti come ottavi: sotto la parentesi le code non ci sono
            for v in valori:
                if v.numerator != 1 or v > Fraction(1, 4) or prima % (2 * v) and lontano > 4 or intero - sum(d[k] for k in t) + 2 * v != m: continue
                if lontano > 4 and intero == m and terz != set(t): continue  # basta togliere le terzine e torna
                if not terz and not par and (v == Fraction(1, 4) or any(d[k] != v for k in t)): continue  # senza parentesi e senza travatura e' una diteggiatura
                if lontano > 1.2 and not terz and any(d[k] != v for k in t): continue
                modi.append((min(lontano, 9) + len(terz ^ set(t)) + 2 * sum(d[k] != v for k in t) + 2 * (prima % (2 * v) != 0), t, v))
        modi.sort(key=lambda z: z[0])
        if modi and (len(modi) == 1 or modi[0][0] < modi[1][0]):
            for k in modi[0][1]:
                for s in q[k]:
                    if s.rhythm.startswith(('note', 'rest')): s.rhythm = s.rhythm.split('_')[0] + '_' + str(int(3 / modi[0][2] / 2)); s._duration = None
            out += q; fatte += 1
        elif intere and visti and tot < m and intero != m: out += b; salve += 1  # la terzina c'e': la battuta e' corta per altro
        else: out += vecchia
    if fatte or salve: print('Terzine ritrovate:', fatte, 'lasciate:', salve)
    return out
