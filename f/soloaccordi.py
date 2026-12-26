# Nei fake book a due righi quello sotto spesso porta solo le sigle: letto come musica diventa note e pause inventate, e i ritocchi per
# le parti a rigo singolo restano spenti. Qui si riconosce, e si tiene la melodia. Un accompagnamento scritto a note non si tocca.
import cv2, numpy as np
from sigle import leggi_fascia
from homr.model import MultiStaff

def raddrizza(im, s):
    """Il rigo dritto, con le righe del pentagramma ad altezza fissa. Torna l'immagine, l'inchiostro, le righe e l'unita'."""
    g = im if im.ndim == 2 else im[:, :, 0]; u = float(s.average_unit_size); xs = [float(p.x) for p in s.grid]; Y = np.array([[float(y) for y in p.y] for p in s.grid])
    X = np.arange(int(max(0, s.min_x - u)), int(min(g.shape[1], s.max_x + u)), dtype=np.float32); T = np.interp(X, xs, Y[:, 0]); su = int(2.5 * u); H = int(9 * u)
    z = cv2.remap(g, np.repeat(X[None], H, 0), (np.arange(H)[:, None] - su + T[None]).astype(np.float32), cv2.INTER_LINEAR, borderValue=255)
    b = cv2.adaptiveThreshold(z, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(5 * u) | 1, 18)
    return z, b, [np.interp(X, xs, Y[:, k]) - T + su for k in range(5)], u

def dritti(b, h):
    """I tratti verticali lunghi almeno h: x, y, larghezza, altezza."""
    o = cv2.morphologyEx(cv2.dilate(b, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((int(h), 1), np.uint8)); return cv2.connectedComponentsWithStats(o, connectivity=8)[2][1:, :4]

def gambi(z, b, righe, u):
    """Quanti gambi di nota: una lettera non arriva a due spazi e mezzo, una stanghetta attraversa tutto il rigo."""
    su = righe[0][0]; return sum(x >= 4 * u and w <= 1.2 * u and h <= 5.5 * u and not (y <= su + .6 * u and y + h >= su + 3.4 * u) for x, y, w, h in dritti(b, 2.5 * u))

def scritte(z, b, righe, u, lettore):
    """Quante sigle complete si leggono dentro il rigo, tolte righe e stanghette."""
    via = np.zeros_like(b); fino = max(3, int(round(.36 * u))); su = righe[0][0]; fondo = int(np.percentile(z, 85))
    for j in range(b.shape[1]):
        d = np.diff(np.concatenate([[0], b[:, j].astype(np.int8), [0]]))
        for a, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if e - a <= fino and min(abs((a + e - 1) / 2 - r[j]) for r in righe) <= .32 * u: via[a:e, j] = 1
    for x, y, w, h in dritti(b, 3.6 * u):
        if w < 1.3 * u and y <= su + .5 * u and y + h >= su + 3.5 * u: via[:, max(0, x - 1):x + w + 1] = 1
    q = z.copy(); q[cv2.dilate(via, np.ones((3, 1), np.uint8)) > 0] = fondo; q = q[int(su - 1.6 * u):int(su + 5.6 * u)]
    q = cv2.copyMakeBorder(q, 2, 3, 0, 0, cv2.BORDER_CONSTANT, value=fondo); H, W = q.shape
    return sum(len(k['t']) > 1 and k['c'] > -.6 and any(c in k['t'][1:] for c in '79-Δm1M6') for k in leggi_fascia(lettore, q, [0, W - 1], [H + 4, H + 4], u, H + 4))

def togli(im, righi, lettore):
    """Righi alternati, melodia e sigle: resta la melodia. Decide per tutta la pagina, con i gambi e con le sigle lette."""
    S = sorted((t for r in righi for s in r.staffs for t in (s.split() if s.is_grandstaff else [s])), key=lambda s: s.min_y)
    note = lambda s: sum(type(x).__name__ == 'Note' for x in s.symbols); testa = []
    while S and not note(S[0]): testa.append(S.pop(0))  # il titolo
    while S and note(S[-1]) < 3 and not any(type(x).__name__ == 'BarLine' for x in S[-1].symbols): S.pop()  # righi vuoti in fondo
    n = len(S) // 2
    if n < 3: return righi
    D = [raddrizza(im, s) for s in S[:2 * n]]; G = [gambi(*d) for d in D]; quota = sum(G[1::2]) / max(1, sum(G[::2])); insieme = len(righi) - len(testa) <= n + 1
    teste = sum(map(note, S[1:2 * n:2])) / max(1, sum(map(note, S[:2 * n:2]))); vuoto = quota <= .25 and teste <= .25  # quasi nessuna nota sotto
    if not vuoto and not insieme: return righi  # righi singoli: uno si' e uno no potrebbero essere solo piu' tranquilli
    L = lettore(); quante = lambda k: sum(scritte(*d, L) for d in D[k::2]); sotto = 0
    for j, k in enumerate(sorted(range(n), key=lambda k: min(2 * k + 1, 2 * (n - 1 - k)))):  # dai due capi della pagina: un pianoforte si scarta a meta' strada
        if j >= n / 2 and not sotto and quota > .45: return righi
        sotto += scritte(*D[2 * k + 1], L)
    if not sotto: return righi
    if not vuoto:
        sigle = (sotto - quante(0)) / n
        if not (sigle >= .2 and quota <= .45 or sigle >= .4 and quota <= .65 or sigle >= .8): return righi
    print('Tolti', n, 'righi di soli accordi'); tieni = S[:2 * n:2] + S[2 * n:]; sx, dx = int(min(s.min_x for s in S)), int(max(s.max_x for s in S)); out = []
    for s in testa + tieni:
        t = s.extend_to_x_range(sx, dx); t.symbols = s.symbols; out.append(MultiStaff([t], []))
    return out
