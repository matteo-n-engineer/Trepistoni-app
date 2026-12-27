# Salti scritti intorno ai righi: D.C., D.S., Fine, Coda, "3x" e i simboli di Segno e Coda. Le scritte le legge lo stesso
# lettore delle sigle, ma qui valgono solo le parole di questo elenco; i simboli si riconoscono dalla sagoma.
import re, base64, difflib, itertools, math, cv2, numpy as np
import sigle, velocita
def _elenco():
    P = {}
    def metti(cosa, *w):
        for s in w: P[s.replace(' ', '')] = cosa
    for s, forme in (('DC', ('D.C.', 'DC', 'D.C', 'Da Capo', 'DA CAPO')), ('DS', ('D.S.', 'DS', 'D.S', 'Dal Segno', 'DAL SEGNO'))):
        for f in forme:
            metti((s, ''), f)
            for d in ('al Fine', 'AL FINE', 'Al Fine', 'al fine'): metti((s, 'fine'), f + d)
            for d in ('al Coda', 'AL CODA', 'Al Coda', 'al coda', 'e poi Coda', 'alla Coda'): metti((s, 'coda'), f + d)
            for d in ('al', 'AL'): metti((s, 'al'), f + d)  # "D.S. al" e poi il simbolo
    metti(('fi',), 'Fine', 'FINE', 'Fine.', 'FINE.', '(Fine)', '(FINE)', '(Fine.)', '(FINE.)'); metti(('tc',), 'To Coda', 'TO CODA', 'To coda', 'al Coda', 'AL CODA', 'Al Coda', 'alla Coda'); metti(('to',), 'To', 'TO'); metti(('cd',), 'Coda', 'CODA')
    metti(('sez', 'Solo'), 'SOLOS', 'Solos', 'SOLO', 'Solo'); metti(('sez', 'Bridge'), 'BRIDGE', 'Bridge')  # una scritta sopra una stanghetta apre una sezione
    for f in ('Break', 'BREAK'):  # solo da mostrare: la musica non cambia
        for (chi, bello), (poi, resto) in itertools.product((('', ''), ('SOLO', 'Solo '), ('Solo', 'Solo '), ('DRUM', 'Drum '), ('DM.', 'Drum ')), (('', ''), ('.', ''), ('To SOLOS', ' to solos'), ('TO SOLOS', ' to solos'), ('to Solos', ' to solos'))):
            for w in (chi + f + poi, '(' + chi + f + poi + ')'): metti(('scr', bello + 'BREAK' + resto), w)
    for n in '23456789': metti(('x', int(n)), n + 'x', n + 'X')
    return P
PAROLE = _elenco(); PICCOLE = {}
for w in PAROLE: PICCOLE.setdefault(re.sub(r'\W', '', w.lower()), []).append(w)

NUMERI = dict(two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, due=2, tre=3, quattro=4, cinque=5, sei=6)
def volte(l):
    """Quante volte si suona il ritornello: "Play 3 times & end on...", "Repeat four times", "(Play 4x)", "3 volte". 0 se non lo dice."""
    q = re.sub(r'[^a-z0-9]', '', l.lower()); n = '([2-9]|' + '|'.join(NUMERI) + ')'
    m = re.match(r'(?:play|repeat|vamp|suona(?:re)?|ripeti|ripetere)' + n + r'(?:times|volte|xs?(?![a-z]))', q) or re.fullmatch(n + r'(?:times|volte|xs?)', q)
    return 0 if not m else NUMERI.get(m[1]) or int(m[1])

class Scritte:
    def __init__(self, lettore, caratteri, sagome):
        self.L = lettore; ix = dict(caratteri) if hasattr(caratteri, 'keys') else {c: i + 1 for i, c in reversed(list(enumerate(caratteri)))}
        self.ix = {c: i for c, i in ix.items() if len(c) == 1 and ord(c) < 128}; self.per = {i: c for c, i in self.ix.items()}; self.S = []
        for s in sagome:
            W, B = (np.frombuffer(base64.b64decode(s[k]), np.int8).reshape(f).astype(np.float32) * s['s' + k] for k, f in (('w', s['f']), ('b', s['f'][1:]))); self.S.append((W, B))
    def _ctc(self, L, w):
        s = [self.ix[c] for c in w]; n = 2 * len(s) + 1; e = np.zeros(n, int); e[1::2] = s; a = np.full(n, -1e9); a[0], a[1] = L[0, 0], L[0, e[1]]
        salta = np.zeros(n, bool); salta[3::2] = e[3::2] != e[1:-2:2]; add = np.logaddexp
        for t in range(1, len(L)):
            b = a.copy(); b[1:] = add(b[1:], a[:-1]); c = np.full(n, -1e9); c[2:] = a[:-2]; b = np.where(salta, add(b, c), b); a = b + L[t, e]
        return float(add(a[-1], a[-2]))
    def parola(self, im):
        """La scritta dell'elenco piu' vicina e quanto perde, per lettera, rispetto alla lettura libera."""
        P = np.array(self.L.prob(im), dtype=np.float64); P[:, 0] += P[:, -1]; P[:, -1] = 0  # lo spazio non conta
        k = P.argmax(axis=1); libera = ''.join(self.per.get(int(c), '?') for i, c in enumerate(k) if c and (i == 0 or c != k[i - 1])); q = re.sub(r'\W', '', libera.lower())
        if not q or len(libera) > 22: return None, -99., libera
        vic = difflib.get_close_matches(q, PICCOLE, n=3, cutoff=.6)
        if not vic: return None, -99., libera
        L = np.log(np.maximum(P, 1e-9)); base = float(L.max(axis=1).sum()); v, w = max((self._ctc(L, w), w) for p in vic for w in PICCOLE[p]); return w, (v - base) / (len(w) + 1), libera
    def simbolo(self, p, u):
        """Segno, Coda o altro? Una piccola rete, addestrata sui disegni dei font musicali liberi, guarda la direzione dei tratti."""
        h, w = p.shape
        if not (1.5 * u <= h <= 5.2 * u and .9 * u <= w <= 5 * u and .42 < w / h < 1.5): return 0, ''
        z = tratti(p, w / h)
        for W, B in self.S: z = np.maximum(0, z) @ W + B
        z = np.exp(z - z.max()); z /= z.sum(); k = int(z[1:].argmax()); return float(z[k + 1]), ('sg', 'co')[k]

def tratti(p, r):
    """Istogrammi delle direzioni dei bordi in 6x5 caselle, piu' l'inchiostro e la forma."""
    a, z = np.percentile(p, 3), np.percentile(p, 92); q = np.clip((p.astype(np.float32) - a) / max(20, z - a), 0, 1); q = cv2.resize((1 - q).astype(np.float32), (40, 48), interpolation=cv2.INTER_AREA)
    q = cv2.copyMakeBorder(q, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0); q = cv2.GaussianBlur(q, (0, 0), 1); x = cv2.Sobel(q, cv2.CV_32F, 1, 0)[4:-4, 4:-4]; y = cv2.Sobel(q, cv2.CV_32F, 0, 1)[4:-4, 4:-4]
    m = np.hypot(x, y); d = np.mod(np.arctan2(y, x), np.pi) / np.pi * 8; i = np.floor(d).astype(int) % 8; f = d - np.floor(d); H = np.zeros((8, 48, 40), np.float32); Y, X = np.mgrid[:48, :40]
    H[i, Y, X] += m * (1 - f); H[(i + 1) % 8, Y, X] += m * f; h = H.reshape(8, 6, 8, 5, 8).sum(axis=(2, 4)).ravel(); h = np.sqrt(h / (h.sum() + 1e-6)) * 5
    return np.concatenate([h, q[4:-4, 4:-4].reshape(6, 8, 5, 8).mean(axis=(1, 3)).ravel(), [math.log(r) * 2]]).astype(np.float32)

def macchie(b, u):
    n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
    return [[int(x), int(x + w), int(y), int(y + h)] for x, y, w, h, a in st[1:] if a >= .03 * u * u and w <= 7 * u and h <= 5.2 * u]

def unisci(q, gap, su):
    """Macchie vicine in orizzontale e alla stessa altezza: riquadri, con dentro i pezzi."""
    g = []
    for c in sorted(q):
        for k in g[::-1]:
            if c[0] - k[1] < gap and min(c[3], k[3]) - max(c[2], k[2]) > -su: k[0] = min(k[0], c[0]); k[1] = max(k[1], c[1]); k[2] = min(k[2], c[2]); k[3] = max(k[3], c[3]); break
        else: g.append(list(c))
    return g

def cerca(S, f, x0, u, eco=None, taglia=False):
    """Salti in una striscia raddrizzata: dizionari con x, x1, y, y1, cosa, c. Con taglia, quel che tocca il bordo di sopra e' una nota dell'altro rigo."""
    f = np.clip(f, 0, 255).astype(np.uint8); H, W = f.shape
    b = cv2.adaptiveThreshold(f, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(4 * u) | 1, 18); q = macchie(b, u); out = []; m = int(.28 * u); P = cv2.copyMakeBorder(f, m, m, m, m, cv2.BORDER_REPLICATE)
    libero = lambda g: not any(min(g[1], o['x1'] - x0) - max(g[0], o['x'] - x0) > .3 * u and min(g[3], o['y1']) - max(g[2], o['y']) > .2 * u for o in out)
    for gap in (.12, .35):  # simboli
        for g in unisci(q, gap * u, 0 if gap < .2 else .3 * u):
            if not libero(g): continue
            v, k = S.simbolo(f[g[2]:g[3], g[0]:g[1]], u)
            if eco and v > .5: eco('simbolo', k, v, f[g[2]:g[3], g[0]:g[1]])
            if v > .9 and (g[2] > 1 or not taglia): out.append(dict(x=g[0] + x0, x1=g[1] + x0, y=g[2], y1=g[3], cosa=(k,), c=v))
    testo = [c for c in q if c[3] - c[2] <= 5 * u and libero(c)]; visti = []
    for gap in (1.5, .75):  # scritte: prima intere, poi parola per parola
        for g in unisci(testo, gap * u, -.15 * u):
            h, w = g[3] - g[2], g[1] - g[0]
            if not (.8 * u <= h <= 5.4 * u and .9 * u <= w <= 26 * u) or w / h > 16 or not libero(g) or g in visti: continue
            visti.append(g); t, c, l = S.parola(P[g[2]:g[3] + 2 * m, g[0]:g[1] + 2 * m])
            if eco and t: eco('scritta', t + '|' + l, c, P[g[2]:g[3] + 2 * m, g[0]:g[1] + 2 * m])
            if volte(l):
                out.append(dict(x=g[0] + x0, x1=g[1] + x0, y=g[2], y1=g[3], cosa=('x', volte(l)), c=0., t=l)); continue
            if not t or c < (-.8 if PAROLE[t][0] == 'scr' and len(t) > 7 else -.55) or PAROLE[t][0] == 'to' and t.lower() not in l.lower(): continue
            if gap < 1 and PAROLE[t][0] in ('fi', 'cd', 'x', 'scr'):  # "Fine" staccato da "D.C. al" non e' un Fine: prima dev'esserci un accordo o niente
                sx = [k for k in unisci(testo, .75 * u, -.15 * u) if 0 < g[0] - k[0] and g[0] - k[1] < 1.5 * u and min(k[3], g[3]) - max(k[2], g[2]) > .15 * u]
                if any(S.L.decifra(S.L.prob(P[k[2]:k[3] + 2 * m, k[0]:k[1] + 2 * m]))[1] < -.4 for k in sx): continue
            out.append(dict(x=g[0] + x0, x1=g[1] + x0, y=g[2], y1=g[3], cosa=PAROLE[t], c=c, t=t))
    # "To" e il simbolo, "D.S. al" e il simbolo: una cosa sola
    via = []
    for o in out:
        if o['cosa'][0] not in ('to', 'tc') and o['cosa'][-1] != 'al': continue
        s = next((k for k in out if k['cosa'] == ('co',) and -.5 * u < k['x'] - o['x1'] < 2.5 * u and min(k['y1'], o['y1']) > max(k['y'], o['y'])), None)
        if s: via.append(s); o['x1'] = s['x1']
        if o['cosa'][0] == 'to': o['cosa'] = ('tc',) if s else ('via',)
        elif o['cosa'][-1] == 'al': o['cosa'] = (o['cosa'][0], 'coda' if s else 'al')
    for o in out:  # la parola accanto al simbolo che dice la stessa cosa
        if o['cosa'][0] == 'cd':
            for k in out:
                if k['cosa'] == ('co',) and min(abs(k['x'] - o['x1']), abs(o['x'] - k['x1'])) < 3 * u: via.append(k)
    return [o for o in out if not any(o is v for v in via) and o['cosa'][0] != 'via']

def leggi(S, pag, eco=None):
    """Salti di tutta la pagina, ognuno sul rigo piu' vicino."""
    R = sorted(pag.righe, key=lambda r: np.median(r['su']))
    cancella = []
    for r in R: r['salti'] = []
    for j in range(len(R) + 1):
        r = R[min(j, len(R) - 1)]; u = r['u']; p = R[j - 1] if 0 < j < len(R) else None
        if j == len(R): giu = r['giu']; alto = min(7 * u, pag.im.shape[0] - 1 - max(giu)); xs = r['x']; tops = [y + alto for y in giu]
        else:
            alto = 8 * u; xs, tops = r['x'], r['su']
            if p: alto = min(14 * u, float(np.min(np.array(tops) - np.interp(xs, p['x'], p['giu']))))
        if alto < 1.6 * u: continue
        x = list(xs); t = list(tops); s = float(np.polyfit(x, t, 1)[0]); x.insert(0, x[0] - 5 * u); t.insert(0, t[0] - 5 * u * s)  # il Segno puo' stare a sinistra del rigo
        f, x0 = sigle.fascia(pag.im, x, [v - .15 * u for v in t], u, alto)
        if j < len(R):  # la velocita' sta sempre sopra il suo rigo; sul primo puo' stare piu' in alto, accanto al titolo
            su = max(alto, min(14 * u, min(t) - 2)) if p is None else alto; g, gx = (f, x0) if su == alto else sigle.fascia(pag.im, x, [v - .15 * u for v in t], u, su)
            for o in velocita.cerca(S.L, g, gx, u):
                r['salti'].append(o); cop = np.interp(o['x'], x, t) - su - .15 * u; cancella.append((max(0, int(cop + o['y'] - .2 * u)), int(cop + o['y1'] + .2 * u), max(0, int(o['x'] - .2 * u)), int(o['x1'] + .2 * u)))
        for o in cerca(S, f, x0, u, eco, p is not None):
            if o['cosa'][0] == 'sez' and (j == len(R) or min(abs(o['x'] - v) for v in [r['x'][0], *r['bar']]) > 3 * u): continue  # "solo" in mezzo a una battuta e' un'indicazione, non una sezione
            sotto = j == len(R) or p is not None and (o['y'] + o['y1']) / 2 < alto * .5 - (1.2 * u if o['cosa'][0] in ('sg', 'co', 'x', 'cd', 'scr') else 0)
            if p and alto < 9 * u and o['cosa'][0] in ('sg', 'co'): sotto = False  # righi stretti: Segno e Coda stanno sopra le sigle del loro rigo, quindi per forza vicino a quello di prima
            if j < len(R) and o['cosa'][0] in ('co', 'cd') and o['x'] < r['x'][0] + 3 * u or o['cosa'][0] == 'sez': sotto = False  # la Coda comincia a capo: il simbolo in testa e' del rigo che segue
            (r if j == len(R) else p if sotto else r)['salti'].append(o)
            cop = np.interp(o['x'], x, t) - alto - .15 * u; a, b = int(cop + o['y'] - .3 * u), int(cop + o['y1'] + .3 * u); cancella.append((max(0, a), b, max(0, int(o['x'] - .2 * u)), int(o['x1'] + .2 * u)))
    tutti = [o for r in R for o in r['salti']]; coda = any(o['cosa'][0] in ('co', 'cd', 'tc') for o in tutti)
    for o in tutti:  # "D.S. al" e poi un simbolo illeggibile: se nella pagina c'e' una Coda, e' quella
        if o['cosa'][-1] == 'al': o['cosa'] = (o['cosa'][0], 'coda' if coda else '')
    if cancella: pag.im = pag.im.copy()
    for a, b, c, d in cancella: pag.im[a:b, c:d] = np.percentile(pag.im[a:b, c:d], 85)  # cosi' "Coda" non diventa un accordo
    return sum(len(r['salti']) for r in R)

def _testo(o):
    k = o['cosa']; W = lambda s: f'<direction data-foto="1" placement="above"><direction-type><words>{s}</words></direction-type></direction>'
    if k[0] in ('DC', 'DS'): return W(('D.C.' if k[0] == 'DC' else 'D.S.') + {'fine': ' al Fine', 'coda': ' al Coda'}.get(k[1], ''))
    if k[0] == 'sez': return f'<direction data-foto="1" placement="above"><direction-type><rehearsal>{k[1]}</rehearsal></direction-type></direction>'
    if k[0] == 'bpm': return velocita.testo(o)
    if k[0] == 'scr': return W(k[1])
    if k[0] == 'x': return W(f'{k[1]}x')
    if k[0] in ('sg', 'co'): return f'<direction data-foto="1"' + (' data-inizio="1"' if o.get('inizio') else '') + f' placement="above"><direction-type>{"<segno/>" if k[0] == "sg" else "<coda/>"}</direction-type></direction>'
    return W({'fi': 'Fine', 'tc': 'To Coda', 'cd': 'Coda'}[k[0]])

def scrivi(xml, pag, scala):
    fine = xml.find('</part>'); testa, coda = xml[:fine], xml[fine:]; pz = re.split(r'(<print new-system="yes"[^>]*/>)', testa); n = -1
    for i in range(2, len(pz), 2):
        n += 1; mis = re.split(r'(?=<measure )', pz[i]); vere = mis if i == len(pz) - 1 else mis[:-1]
        if n >= len(pag.righe): break
        if not vere: continue  # rigo senza note, non ha battute sue
        r = pag.righe[n]; X = [[(int(a) - pag.dx) / scala for a in re.findall(r'imgpos: (-?\d+),', re.split(r'<backup>', m)[0])] for m in vere]
        C = sigle._confini(r, len(vere), [min(x) if x else None for x in X], [max(x) if x else None for x in X]); N = len(vere)
        for o in r.get('salti', []):
            finale = o['cosa'][0] in ('DC', 'DS', 'fi', 'tc'); x = (o['x'] + o['x1']) / 2 if finale or o['cosa'][0] in ('sg', 'co') else o['x'] + .5 * r['u']
            k = next((k for k in range(N) if x < C[k + 1]), N - 1); f = (x - C[k]) / max(1, C[k + 1] - C[k])
            if finale and k and f < .15: k -= 1
            if o['cosa'][0] == 'sg' and k < N - 1 and C[k + 1] - x < 1.2 * r['u']: k += 1
            if o['cosa'][0] == 'co': o['inizio'] = f < .15
            if o['cosa'][0] in ('bpm', 'scr'): k = next((q for q in range(k, N) if '<note' in vere[q]), k)  # la doppia stanghetta in testa al rigo lascia una battuta vuota
            p = vere[k].find('<note')
            if p >= 0: vere[k] = vere[k][:p] + _testo(o) + vere[k][p:]
        pz[i] = ''.join(vere if i == len(pz) - 1 else vere + mis[-1:])
    return ''.join(pz) + coda
