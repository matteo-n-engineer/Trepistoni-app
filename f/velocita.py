# La velocita' scritta sul foglio: una nota, l'uguale e un numero, per esempio "(♩ = 208)". L'uguale e la nota si riconoscono
# dalla forma, il numero lo legge il lettore delle sigle.
import re, cv2, numpy as np
MINIMO, MASSIMO = 30, 300  # se si perde una cifra, 152 diventa 15 e si scarta
CIFRE = str.maketrans('IlSOoZ', '115002')  # dopo l'uguale c'e' un numero: queste lettere sono cifre scritte a mano

def _pezzi(b, u):
    n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
    return [(int(x), int(x + w), int(y), int(y + h), i) for i, (x, y, w, h, a) in enumerate(st[1:], 1) if a >= .02 * u * u and w <= 5 * u and h <= 5 * u], lab

def _uguali(P, u):
    """Due trattini uguali, uno sopra l'altro."""
    T = [p for p in P if .4 * u < p[1] - p[0] < 1.8 * u and p[3] - p[2] < .75 * u and p[1] - p[0] > 1.25 * (p[3] - p[2])]
    for a in T:
        for c in T:
            wa, wc = a[1] - a[0], c[1] - c[0]; d = (c[2] + c[3] - a[2] - a[3]) / 2
            if .2 * u < d < 1.1 * u and min(wa, wc) > .6 * max(wa, wc) and min(a[1], c[1]) - max(a[0], c[0]) > .6 * min(wa, wc): yield min(a[0], c[0]), max(a[1], c[1]), a[2], c[3], (a[4], c[4])

def _nota(m, u):
    """Che nota e': testa in basso e gambo sottile a destra. None se non lo e'."""
    h, w = m.shape
    if not (1.3 * u <= h <= 4.5 * u and .5 * u <= w <= 2.6 * u and h > 1.15 * w): return None
    righe = m[int(.12 * h):int(.45 * h)]; largo = float(np.median([np.argmin(np.append(r[np.argmax(r):], False)) for r in righe]))  # quanto e' spesso il gambo, senza la coda della croma
    testa = m[int(.62 * h):]; col = np.flatnonzero(testa.any(axis=0))
    if not righe.any(axis=1).all() or largo > .5 * u or not len(col) or testa.sum(axis=1).max() < max(.45 * u, 2 * largo): return None
    x = float(np.median([np.flatnonzero(r)[0] for r in righe[-max(1, len(righe) // 4):]])); destra = np.flatnonzero(m[:int(.6 * h)].any(axis=0))[-1] - x - largo
    if x < col[0] + .3 * (col[-1] - col[0]): return None  # guardato appena sopra la testa, che a mano il gambo pende. Se sta a sinistra e' una b, una h o una nota girata
    C, ger = cv2.findContours(np.pad(m.astype(np.uint8), 1), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[-2:]
    buco = sum(cv2.contourArea(c) for c, g in zip(C, ger[0]) if g[3] >= 0)
    if destra > .4 * u: return 'eighth' if buco < .06 * u * u else None
    return 'half' if buco > .06 * u * u else 'quarter'

def cerca(L, f, x0, u):
    """Le velocita' scritte in una striscia: x, x1, y, y1 e cosa = ('bpm', numero, valore della nota, col punto)."""
    f = np.clip(f, 0, 255).astype(np.uint8)
    for soglia in (18, 60):  # a bassa risoluzione i due trattini dell'uguale si toccano: si riprova tenendo solo l'inchiostro piu' scuro
        out = _cerca(L, f, x0, u, cv2.adaptiveThreshold(f, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(4 * u) | 1, soglia))
        if out: break
    return out

def _cerca(L, f, x0, u, b):
    out = []; P, lab = _pezzi(b, u); m = int(.28 * u)
    for a, z, su, giu, chi in _uguali(P, u):
        cy = (su + giu) / 2; altri = [p for p in P if p[4] not in chi]; punto = False; nota = sx = None
        for p in sorted((p for p in altri if a - 3 * u < p[0] and p[1] < a + .3 * u and p[3] > cy - .3 * u and p[2] < cy + 1.5 * u), key=lambda p: -p[1]):
            w, h = p[1] - p[0], p[3] - p[2]
            if max(w, h) < .6 * u:
                if p[2] > cy - .6 * u: punto = True  # il punto sta accanto alla testa
                continue
            if a - p[1] < 1.8 * u and p[2] < cy < p[3] + .5 * u: nota = _nota(lab[p[2]:p[3], p[0]:p[1]] == p[4], u)
            sx = p; break
        if not nota: continue
        fine, alto, basso = z, cy, cy; k = []  # le cifre: quel che segue l'uguale, all'altezza del pezzo prima (a mano il numero sale)
        for p in sorted(altri):
            if p[0] < z - .2 * u or p[3] - p[2] < .7 * u or p[2] > basso + .3 * u or p[3] < alto - .3 * u: continue
            if p[0] - fine > (1.6 if not k else .8) * u or len(k) == 4: break
            k.append(p); fine = max(fine, p[1]); alto, basso = p[2] + .3 * u, p[3] - .3 * u
        for n in range(len(k), 0, -1):  # gli ultimi pezzi possono essere la parola che segue: se confondono, si tolgono
            q = k[:n]; y0, y1, d0, d1 = min(p[2] for p in q), max(p[3] for p in q), q[0][0], max(p[1] for p in q)
            g = np.where(np.isin(lab[y0:y1, d0:d1], [p[4] for p in altri if p not in q] + list(chi)), 255, f[y0:y1, d0:d1]).astype(np.uint8)
            r = re.match(r'(\d{2,3})(?!\d)', L.libera(cv2.copyMakeBorder(g, m, m, m, m, cv2.BORDER_CONSTANT, value=255)).translate(CIFRE))
            if r and MINIMO <= int(r[1]) <= MASSIMO: out.append(dict(x=sx[0] + x0, x1=d1 + x0, y=min(sx[2], y0), y1=max(sx[3], y1), cosa=('bpm', int(r[1]), nota, punto))); break
    return out

def testo(o):
    _, n, nota, punto = o['cosa']
    return f'<direction data-foto="1" placement="above"><direction-type><metronome><beat-unit>{nota}</beat-unit>{"<beat-unit-dot/>" if punto else ""}<per-minute>{n}</per-minute></metronome></direction-type></direction>'
