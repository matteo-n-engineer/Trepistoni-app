# Segni di ripetizione, che il lettore non conosce: battuta (una barra con due puntini), due battute (due barre a cavallo
# della stanghetta), movimento (una barra sola). Li cerco nell'immagine del rigo e correggo la lista dei simboli:
# al loro posto va un Si, che viaggia con la sua posizione e nell'app diventa la musica ricopiata.
import re, cv2, numpy as np
from homr.transformer.vocabulary import EncodedSymbol, empty
def suona(s): return s.rhythm.startswith(('note', 'rest', 'measureRest'))
TESTA = ('clef', 'keySignature', 'timeSignature')

def segni(im, ys):
    """Stanghette [x0, x1, spessa] e segni (tipo, x), in pixel dell'immagine del rigo."""
    g = im if im.ndim == 2 else im[:, :, 0]; H, W = g.shape; y0, y1 = float(ys[0]), float(ys[-1]); u = (y1 - y0) / 4; ym = float(ys[2])
    b = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(5 * u) | 1, 18).astype(np.uint8)
    c = b.copy(); fino = max(3, int(round(.36 * u)))
    for x in range(W):  # via le righe del pentagramma
        d = np.diff(np.concatenate([[0], b[:, x].astype(np.int8), [0]]))
        for a, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if e - a <= fino and min(abs((a + e - 1) / 2 - y) for y in ys) <= .32 * u: c[a:e, x] = 0
    largo = cv2.dilate(b, np.ones((1, 3), np.uint8))
    pieno = largo[int(y0) + 1:int(y1)].mean(axis=0) > .93; fuori = (largo[int(y0 - u):int(y0 - .15 * u)].mean(axis=0) > .9) | (largo[int(y1 + .15 * u) + 1:int(y1 + u) + 1].mean(axis=0) > .9)
    bar = []; x = 0
    while x < W:
        if not pieno[x]: x += 1; continue
        z = x
        while z < W and pieno[z]: z += 1
        if z - x <= 1.1 * u and not fuori[x:z].all():
            bar.append([x, z, z - x - 2 > .38 * u])
        x = z
    # un gambo lungo quanto il rigo ha la testa di una nota attaccata da una parte sola
    def testa(k):
        q = c[max(0, int(y0 - 1.2 * u)):int(y1 + 1.2 * u), max(0, min(k)):max(0, max(k))]; return q.size > 0 and cv2.erode(q, np.ones((max(2, int(.45 * u)), q.shape[1]), np.uint8), borderValue=0).any()
    w = max(3, int(.45 * u)); bar = [p for p in bar if p[2] or testa((p[0] - w, p[0] - 1)) == testa((p[1] + 1, p[1] + w))]
    for p in bar:  # tolgo la stanghetta, ma non i segni che la attraversano
        c[:, p[0]:p[1]] = (c[:, max(0, p[0] - 1)] | c[:, min(W - 1, p[1])])[:, None] if not p[2] and p[0] > 1 and testa((p[0] - w, p[0] - 1)) else 0
    n, lab, st, ce = cv2.connectedComponentsWithStats(c, connectivity=8); barre = []; punti = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i]); cx, cy = ce[i]
        if .15 * u <= w <= .85 * u and .15 * u <= h <= .85 * u and abs(cy - ym) < 1.2 * u and a > .5 * w * h: punti.append((cx, cy)); continue
        if not (1.45 * u <= h <= 3.3 * u and .9 * u <= w <= 3.8 * u and abs(y + h / 2 - ym) < .55 * u): continue
        m = lab[y:y + h, x:x + w] == i; r = np.arange(h); q = m.sum(axis=1)
        if q.min() == 0: continue
        cen = (m * np.arange(w)).sum(axis=1) / q; int_ = slice(max(1, int(.12 * h)), h - max(1, int(.12 * h)))
        k, z = np.polyfit(r[int_], cen[int_], 1); err = np.abs(cen[int_] - (k * r[int_] + z)).max()
        if -1.9 < k < -.3 and err < .24 * u and np.median(q) >= .32 * u and q[int_].max() < 1.6 * np.median(q) + 1 and q[int_].min() > .5 * np.median(q): barre.append([x, x + w, cx])
    barre.sort(); gr = []
    for q in barre:
        if gr and q[2] - gr[-1][-1] < 1.7 * u: gr[-1].append(q[2])
        else: gr.append([q[2]])
    out = []
    for q in gr:
        a, z = q[0], q[-1]; cx = (a + z) / 2
        doppia = len(q) > 1 or any(p[0] - 1 <= cx <= p[1] + 1 for p in bar)  # solo il segno di due battute sta sopra una stanghetta
        due = doppia and len(q) == 1 or any(a - 2.2 * u < px < a and py < ym for px, py in punti) and any(z < px < z + 2.2 * u and py > ym for px, py in punti)
        out.append((('due' if doppia else 'battuta') if due else 'tempo', cx))
    # i puntini di ritornello stanno attaccati a una stanghetta spessa
    for p in bar:
        p.append(sum(p[0] - 1.6 * u < px < p[0] for px, _ in punti) >= 2 and 'fine' or ''); p.append(sum(p[1] < px < p[1] + 1.6 * u for px, _ in punti) >= 2 and 'inizio' or '')
    return bar, out, u

def _stanga(bar, i):
    """Che stanghetta e' la numero i, guardando anche quelle attaccate."""
    if i is None: return 'barline'
    j = [i]
    while j[0] > 0 and bar[j[0]][0] - bar[j[0] - 1][1] < 8: j.insert(0, j[0] - 1)
    while j[-1] < len(bar) - 1 and bar[j[-1] + 1][0] - bar[j[-1]][1] < 8: j.append(j[-1] + 1)
    q = [bar[k] for k in j]; f, i_ = any(p[3] for p in q), any(p[4] for p in q)
    if any(p[2] for p in q): return 'repeatEndStart' if f and i_ else 'repeatEnd' if f else 'repeatStart' if i_ else 'bolddoublebarline'
    return 'doublebarline' if len(q) > 1 else 'barline'

def _x(s): return None if s.coordinates is None else float(np.asarray(s.coordinates, dtype=float).reshape(-1)[0])

def spesse(r, im, ys):
    """Una stanghetta spessa in mezzo al rigo che il lettore ha saltato: di solito e' il ritornello che comincia dopo l'anacrusi."""
    bar, _, u = segni(im, ys); muro = lambda s: 'barline' in s.rhythm or 'repeat' in s.rhythm
    for i, p in enumerate(bar):
        if not p[2]: continue
        x = (p[0] + p[1]) / 2; T = [n for n, s in enumerate(r) if suona(s) and _x(s) is not None]
        a = [n for n in T if _x(r[n]) < x - .5 * u]; z = [n for n in T if _x(r[n]) > x + .5 * u]
        if not a or not z or a[-1] > z[0]: continue  # in testa, in coda, o posizioni che non tornano
        if any(muro(s) for s in r[a[-1]:z[0]]): continue
        vicini = r[a[-2] if len(a) > 1 else 0:z[1] if len(z) > 1 else len(r)]  # il lettore l'ha vista, ma una nota piu' in la'
        if any('repeat' in s.rhythm or 'bold' in s.rhythm for s in vicini): continue
        t = _stanga(bar, i)
        if t == 'bolddoublebarline' and not any(muro(s) for s in r[:z[0]]) and any(s.rhythm.startswith('clef') for s in r[:a[0]]): t = 'repeatStart'
        if 'repeat' not in t: continue  # senza puntini, a meta' foglio, puo' essere un gambo grosso
        r.insert(a[-1] + 1, EncodedSymbol(t)); print('Stanghetta spessa ritrovata:', t)
    return r

def correggi(r, im, ys, tenuti):
    """Mette i segni trovati nella lista dei simboli del rigo. In tenuti finiscono (simbolo, tipo)."""
    bar, q, u = segni(im, ys)
    q = [s for s in q if not any(t.rhythm.startswith('timeSignature') and _x(t) is not None and abs(_x(t) - s[1]) < 2 * u for t in r)]  # la diagonale di un 4
    if not q: return r
    ym = float(ys[2])
    def nota(x, tipo):
        s = EncodedSymbol('note_4' if tipo == 'tempo' else 'note_1', 'B4', empty, empty, empty, 'upper', (float(x), ym)); tenuti.append((s, tipo)); return s
    mezzo = [(p[0] + p[1]) / 2 for p in bar]; misura = lambda x: sum(m < x for m in mezzo)
    # una barra tutta sola nella battuta la ripete intera, anche se i puntini non si vedono
    def sola(x):
        n = misura(x); return n < len(bar) and sum(misura(z) == n for _, z in q) == 1 and not any(s.rhythm.startswith('note') and _x(s) is not None and misura(_x(s)) == n and abs(_x(s) - x) > 2 * u for s in r)
    q = [('battuta' if t == 'tempo' and sola(x) else t, x) for t, x in q]
    # movimenti: il lettore di solito ci vede un Si. Le posizioni che da' sono approssimate, quindi li accoppio in ordine
    S = [x for t, x in q if t == 'tempo']; T = [n for n, s in enumerate(r) if suona(s) and _x(s) is not None]; NO = 20 * u
    def costo(n, x):
        d = abs(_x(r[n]) - x); b4 = r[n].rhythm.startswith('note') and r[n].pitch[:2] == 'B4'
        return d if b4 and d < 14 * u else d + 2 * u if d < .9 * u else 1e9
    D = np.zeros((len(S) + 1, len(T) + 1)); D[:, 0] = np.arange(len(S) + 1) * NO
    for i in range(1, len(S) + 1):
        for j in range(1, len(T) + 1): D[i, j] = min(D[i, j - 1], D[i - 1, j] + NO, D[i - 1, j - 1] + costo(T[j - 1], S[i - 1]))
    i, j, manca = len(S), len(T), []
    while i:
        if j and D[i, j] == D[i, j - 1]: j -= 1
        elif D[i, j] == D[i - 1, j] + NO: i -= 1; manca.append(S[i])
        else: i -= 1; j -= 1; r[T[j]] = nota(S[i], 'tempo')
    for x in manca[::-1]:
        n = next((k for k, s in enumerate(r) if suona(s) and _x(s) is not None and _x(s) > x), None)
        if n is None: n = max([k for k, s in enumerate(r) if suona(s)], default=len(r) - 1) + 1
        elif misura(_x(r[n])) > misura(x):  # la nota dopo sta oltre una stanghetta
            m = n
            while m > 0 and not ('barline' in r[m].rhythm or 'repeat' in r[m].rhythm) and (m == n or not suona(r[m])): m -= 1
            if 'barline' in r[m].rhythm or 'repeat' in r[m].rhythm: n = m
        r.insert(n, nota(x, 'tempo'))
    B = [s for s in q if s[0] != 'tempo']; k = 0
    def lati(tipo, x):
        c = [n for n, p in enumerate(bar) if (p[0] + p[1]) / 2 < x - (.9 * u if tipo == 'due' else 0)]; d = [n for n, p in enumerate(bar) if (p[0] + p[1]) / 2 > x + (.9 * u if tipo == 'due' else 0)]
        return (c[-1] if c else None), (d[0] if d else None)
    while k < len(B):
        L, R = lati(*B[k]); g = [(B[k], R)]; k += 1; sx = bar[L][0] if L is not None else B[k - 1][1] - 4 * u
        def dopo(R): return next((n for n, s in enumerate(r) if suona(s) and _x(s) is not None and _x(s) > (bar[R][1] if R is not None else im.shape[1]) - .3 * u), None)
        while k < len(B):  # segni di fila, senza note in mezzo
            j = dopo(g[-1][1])
            if j is not None and _x(r[j]) < B[k][1] - 1.2 * u and _x(r[j]) < (bar[lati(*B[k])[0]][0] if lati(*B[k])[0] is not None else 0): break
            g.append((B[k], lati(*B[k])[1])); k += 1
        j = dopo(g[-1][1]); prima = [n for n, s in enumerate(r[:j]) if suona(s) and _x(s) is not None and _x(s) < sx + .3 * u]
        if prima: i = prima[-1] + 1
        else:
            i = 0
            while i < len(r) and r[i].rhythm.startswith(TESTA): i += 1
        m = [n for n in range(i, j if j is not None else i) if 'barline' in r[n].rhythm or 'repeat' in r[n].rhythm]
        if m: j = m[-1] + 1  # quel che segue l'ultima stanghetta e' gia' della battuta dopo, dovunque dica di stare
        elif prima and j is not None:  # il segno cade in mezzo a una battuta: va prima o dopo, dalla parte che ha meno note
            muro = lambda n: 'barline' in r[n].rhythm or 'repeat' in r[n].rhythm
            a, z = i, j
            while a > 0 and not muro(a - 1) and not r[a - 1].rhythm.startswith(TESTA): a -= 1
            while z < len(r) and not muro(z): z += 1
            if z - j >= i - a: i = j = a; prima = [n for n in prima if n < a]
            else: i = j = min(z + 1, len(r))
        via = r[i:j]; tieni = [s for s in via if s.rhythm.startswith(TESTA) or not m and s.rhythm.startswith('note') and s.rhythm.rstrip('.') not in ('note_0', 'note_1')]; nuovo = []
        t = _stanga(bar, L)
        if prima or t in ('repeatStart', 'repeatEndStart'): nuovo.append(EncodedSymbol(t if prima else 'repeatStart'))
        for (tipo, x), R in g:
            if tipo == 'due': nuovo += [nota(x - 1.5 * u, 'due'), EncodedSymbol('barline'), nota(x + 1.5 * u, 'due')]
            else: nuovo.append(nota(x, 'battuta'))
            nuovo.append(EncodedSymbol(_stanga(bar, R)))
        r = r[:i] + nuovo + tieni + (r[j:] if j is not None else [])
    print('Segni di ripetizione:', ' '.join(f'{t}@{x:.0f}' for t, x in q)); return r

def segna(xml, tenuti):
    """Scrive su ogni nota finta che segno era, ritrovandola dalla posizione."""
    P = {}
    for s, t in tenuti:
        if s.image_coordinates is not None: P[tuple(int(round(float(v))) for v in s.image_coordinates)] = t
    def una(m):
        p = re.search(r'imgpos: (-?\d+), (-?\d+)', m[0])
        if not p: return m[0]
        x, y = int(p[1]), int(p[2]); t = next((t for (a, b), t in P.items() if abs(a - x) < 2 and abs(b - y) < 2), None)
        return m[0].replace('<note', f'<note data-ripeti="{t}"', 1) if t else m[0]
    return re.sub(r'<note[ >].*?</note>', una, xml, flags=re.S) if P else xml
