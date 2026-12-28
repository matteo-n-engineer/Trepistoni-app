# La corona: un arco aperto in basso con un punto in mezzo. Si riconosce dalla forma, a stampa e a mano.
import re, cv2, numpy as np
import sigle

def _arco(m, u):
    """E' un arco sottile, alto in mezzo e coi capi in basso? Da' la riga interna dell'arco per ogni colonna, None se non lo e'."""
    h, w = m.shape
    if not (1.3 * u <= w <= 5 * u and .5 * u <= h <= 2.6 * u and .38 <= h / w <= 1.05) or not m.any(axis=0).all(): return None
    su = m.argmax(axis=0); giu = h - 1 - m[::-1].argmax(axis=0); a = max(1, w // 5); c = slice(2 * w // 5, max(2 * w // 5 + 1, 3 * w // 5))
    if (giu - su)[c].max() > min(.85 * u, .6 * h): return None  # in mezzo e' un tratto solo
    if su[c].min() > .2 * h or min(giu[:a].max(), giu[-a:].max()) < .6 * h: return None
    if giu[c].max() > .62 * h or m.sum() > .62 * h * w: return None
    x = np.arange(w); p = np.polyfit(x, (su + giu) / 2, 2)
    return giu if p[0] > 0 and .22 * w < -p[1] / (2 * p[0]) < .78 * w else None

def cerca(f, x0, u):
    """Le corone in una striscia: dizionari con x, x1, y, y1 e pezzi, i suoi punti d'inchiostro."""
    f = np.clip(f, 0, 255).astype(np.uint8); out = []
    b = cv2.adaptiveThreshold(f, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(4 * u) | 1, 18)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if not (1.3 * u <= w <= 5 * u and .5 * u <= h <= 2.6 * u): continue
        giu = _arco(lab[y:y + h, x:x + w] == i, u)
        if giu is None: continue
        fondo = min(f.shape[0], int(y + h + .45 * u)); dentro = lab[y:fondo, x:x + w]; punto = None; altro = False
        for k in np.unique(dentro):
            if k in (0, i): continue
            px, py, pw, ph, pa = (int(v) for v in st[k]); cx = px + pw / 2 - x
            if pa < .02 * u * u: continue
            if max(.13 * w, .2 * u) <= max(pw, ph) <= .9 * u and max(pw, ph) <= 2.2 * min(pw, ph) and pa > .5 * pw * ph and .28 * w < cx < .72 * w and py > y + giu[int(cx)] and py + ph / 2 < y + h + .25 * u:
                altro |= punto is not None; punto = k
            elif (dentro[:max(1, int(h - .15 * u)), int(.15 * w):int(.85 * w)] == k).sum() > .06 * u * u: altro = True  # sotto l'arco c'e' dell'altro: e' una legatura
        if punto is not None and not altro: out.append(dict(x=x + x0, x1=x + w + x0, y=y, y1=max(y + h, int(st[punto][1] + st[punto][3])), pezzi=np.isin(dentro, (i, punto))))
    return out

def leggi(pag):
    """Le corone della pagina, ognuna sul rigo che ha sotto. Si cancellano dall'immagine, se no diventano pezzi di accordi."""
    for r in pag.righe: r['corone'] = []
    if not pag.righe: return 0
    C = cerca(pag.im, 0, float(np.median([r['u'] for r in pag.righe]))); n = 0
    for o in C:
        x = (o['x'] + o['x1']) / 2
        sotto = [(np.interp(x, r['x'], r['su']) - o['y1'], k) for k, r in enumerate(pag.righe) if r['x'][0] - r['u'] < x < r['x'][-1] + r['u']]
        sotto = [(d, k) for d, k in sotto if -.8 * pag.righe[k]['u'] < d < 9 * pag.righe[k]['u']]
        if not sotto: continue
        if not n: pag.im = pag.im.copy()
        pag.righe[min(sotto)[1]]['corone'].append(o); n += 1
        m = cv2.dilate(np.pad(o['pezzi'].astype(np.uint8), 2), np.ones((5, 5), np.uint8)); y, a = o['y'] - 2, o['x'] - 2
        z = pag.im[max(0, y):y + m.shape[0], max(0, a):a + m.shape[1]]; m = m[max(0, -y):, max(0, -a):][:z.shape[0], :z.shape[1]]; z[m > 0] = np.percentile(z, 85)
    return n

def _togli(x):
    x = re.sub(r'<fermata\b[^>]*?/>|<fermata\b[^>]*>.*?</fermata>', '', x); return re.sub(r'<notations>\s*</notations>|<notations ?/>', '', x)

def scrivi(xml, pag, scala):
    """Mette le corone sulla nota, o sulla pausa, che hanno sotto. Quelle di homr si buttano: scambia per corone i segni di ripetizione e le legature."""
    xml = _togli(xml); fine = xml.find('</part>'); testa, coda = xml[:fine], xml[fine:]; pz = re.split(r'(<print new-system="yes"[^>]*/>)', testa); n = -1
    for i in range(2, len(pz), 2):
        n += 1; mis = re.split(r'(?=<measure )', pz[i]); vere = mis if i == len(pz) - 1 else mis[:-1]
        if n >= len(pag.righe): break
        r = pag.righe[n]
        if not vere or not r.get('corone'): continue
        X = [[(int(a) - pag.dx) / scala for a in re.findall(r'imgpos: (-?\d+),', m.split('<backup>')[0])] for m in vere]
        C = sigle._confini(r, len(vere), [min(x) if x else None for x in X], [max(x) if x else None for x in X])
        for o in r['corone']:
            x = (o['x'] + o['x1']) / 2; k = next((k for k in range(len(vere)) if x < C[k + 1]), len(vere) - 1); k = next((q for q in range(k, len(vere)) if '<note' in vere[q]), k)
            N = [(abs((int(p[1]) - pag.dx) / scala - x) if p else 1e9, q, m.start(), m.end()) for q, v in enumerate(vere) for m in re.finditer(r'<note\b.*?</note>', v.split('<backup>')[0], re.S) if '<chord' not in m[0] for p in [re.search(r'imgpos: (-?\d+),', m[0])]]
            vicina = min(N, default=None)  # una nota proprio sotto vale piu' delle stanghette, che possono essere viste male
            if not vicina or vicina[0] > 1.5 * r['u']: vicina = min((q for q in N if q[1] == k), default=None)
            if not vicina: continue
            _, k, a, b = vicina; t = vere[k][a:b]
            if '<fermata' in t: continue
            if '</notations>' in t: t = t.replace('</notations>', '<fermata/></notations>', 1)
            else: q = re.search(r'<lyric|<!-- imgpos|</note>', t).start(); t = t[:q] + '<notations><fermata/></notations>' + t[q:]
            vere[k] = vere[k][:a] + t + vere[k][b:]
        pz[i] = ''.join(vere if i == len(pz) - 1 else vere + mis[-1:])
    return ''.join(pz) + coda
