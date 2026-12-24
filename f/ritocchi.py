# Aggiustamenti attorno a homr, senza toccarne il codice, per parti a rigo singolo:
# - fake book e manoscritti stampano la chiave solo sul primo rigo: negli altri il lettore ne inventa una.
#   Prima guardo se la chiave e' stampata davvero: se c'e' non tocco niente (puo' essere un cambio vero),
#   se manca incollo l'ultima valida con la sua armatura e faccio rileggere, se non e' chiaro segno il rigo;
# - righi vicini scambiati per un pianoforte.
import re, cv2, numpy as np, ripeti
from homr.model import MultiStaff
from homr.transformer.vocabulary import EncodedSymbol
N = 'CDEFGAB'
MEZZO = {'G': 4, 'F': 3, 'C': 0}  # nota della chiave, come gradino
OTT = {'G': 4, 'F': 3, 'C': 4}
stato = {'singoli': False}
def azzera(): stato.update(chiave=None, campioni={}, righi=0, dubbi=[], segni=[])
def pagina(): stato.update(righi=0, dubbi=[], segni=[])
azzera()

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
    if g - s >= 5.6 and s < -.5 and g > 4.5 and 1.7 <= w: return 'G'      # sporge sopra e sotto
    if 2 <= w <= 3.4 and -.6 <= s <= .7 and 2.2 <= g <= 3.5 and ink >= 1.6: return 'F'  # solo la meta' di sopra
    if 2.1 <= w <= 3.2 and 3.5 <= g - s <= 4.8 and ink >= 4: return 'C'   # alta un rigo, tanto inchiostro
    if w < 1.75 or w > 3.4 and g - s <= 5.4 and x < 1.9 and ink < 2.1 * w: return ''  # nota sola, o note unite da una travatura
    return None

def possibile(k, c):
    """Il primo simbolo potrebbe almeno essere la chiave c? Serve quando la forma non e' chiara."""
    a, b, s, g, _ = k['gr'][0]; s = (s - k['y0']) / k['u']; g = (g - k['y0']) / k['u']
    return {'G': g - s > 5.4, 'F': g < 4 and s < 1.2, 'C': 3.3 < g - s < 5}[c[5]]

def ritaglia(im, k, armatura):
    """La chiave con la sua armatura, fino al primo spazio vuoto dopo gli accidenti."""
    u = k['u']; a, e = k['gr'][0][:2]
    if e - a > 3.6 * u:  # attaccata al simbolo dopo (scrittura a mano): taglio dove c'e' meno inchiostro
        col = k['c'][int(k['y0'] - 2 * u):int(k['y0'] + 6 * u), a + int(2 * u):a + int(3.6 * u)].sum(axis=0)
        return im[:, k['x0']:a + int(2 * u) + int(col.argmin())].copy(), (k['y0'], k['y0'] + 4 * u)
    if armatura:
        dopo = [t for t in k['gr'] if t[0] >= e - 1]
        if dopo and dopo[0][0] < e + 1.6 * u: e = max(e, int(dopo[0][0] + (.86 * abs(armatura) - .1) * u))
        pieno = k['c'][int(k['y0'] - 2 * u):int(k['y0'] + 6 * u)].any(axis=0)
        while e < len(pieno) - 1 and pieno[e]: e += 1
    return im[:, k['x0']:e + max(2, int(.35 * u))].copy(), (k['y0'], k['y0'] + 4 * u)

def accidenti(k):
    """In testa ci sono diesis o bemolli staccati da ogni nota? Allora e' un'armatura nuova, stampata senza chiave."""
    u = k['u']; n = 0; q = k['gr']; fine = 0
    for a, b, s, g, ink in q:
        w, h = (b - a) / u, (g - s) / u
        if not (.45 <= w <= 7.5 and 1.7 <= h <= 5 and ink / u / u < 1.15 * w + .2) or n and a - fine > .8 * u: break
        # una nota ha il gambo, alto almeno 3 spazi in una colonna sola
        pezzo = k['c'][int(s):int(g), a:b]
        if pezzo.size and pezzo.mean(axis=0).max() * h > 2.95: break
        n += 1; fine = b
    return n > 0 and (n == len(q) or q[n][0] - fine > .75 * u)

def incolla(im, k, campione):
    """Mette davanti al rigo la chiave ritagliata, e dice come tornare alle coordinate di prima."""
    pezzo, r = campione; H, W = im.shape[:2]; y0, y1 = k['y0'], k['y0'] + 4 * k['u']
    z0 = (y1 - y0) / (r[1] - r[0]); w = max(8, int(pezzo.shape[1] * z0)); bianco = 255 if im.ndim == 2 else (255, 255, 255)
    p = cv2.warpAffine(pezzo, np.float32([[z0, 0, 0], [0, z0, y0 - r[0] * z0]]), (w, H), borderValue=bianco, flags=cv2.INTER_AREA if z0 < 1 else cv2.INTER_LINEAR)
    # la carta di una foto non e' bianca: stesso fondo a sinistra e a destra
    p = np.clip(p.astype(np.float32) * (np.percentile(im[int(y0):int(y1)], 80) / max(1, np.percentile(p[int(y0):int(y1)], 80))), 0, 255).astype(im.dtype)
    # il segno di ritornello confonde la lettura: lo taglio via e lo rimetto io dopo
    x0 = (k['gr'][0][1] + 1 if k['gr'] and k['gr'][0][1] - k['gr'][0][0] < 2.4 * k['u'] else k['x0']) if k['spessa'] else max(k['fine'], int(k['gr'][0][0] - k['u'])) if k['gr'] else k['fine']  # via il vuoto davanti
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

def installa(M, SP, pagina_sigle=None):
    vero, leggi, immagine = M.parse_staffs, SP.parse_staff_tromr, SP.parse_staff_image
    def rigo_immagine(debug, index, staff, image, regions, config, page_to_input_image=None):
        q = immagine(debug, index, staff, image, regions, config, page_to_input_image)
        if pagina_sigle is not None and q and any(staff is t for t in stato.get('primi', [])):  # solo il rigo piu' alto di ogni sistema
            pagina_sigle.rigo(image, staff, [float(b.center[0]) for b in staff.symbols if type(b).__name__ == 'BarLine'])
            stato['scala'] = (page_to_input_image((1000., 0.))[0] - page_to_input_image((0., 0.))[0]) / 1000
        return q
    def uno(staff_image, staff, config):
        r = chiave(staff_image, staff, config)
        if not stato['singoli'] or not r: return r
        try: return ripeti.correggi(list(r), staff_image, [float(y) for y in staff.grid[0].y], stato['segni'])
        except Exception as e: print('Segni di ripetizione saltati:', e); return r
    def chiave(staff_image, staff, config):
        if not stato['singoli']: return leggi(staff_image=staff_image, staff=staff, config=config)
        i = stato['righi']; k = inchiostro(staff_image, [float(y) for y in staff.grid[0].y]); che = stampata(k); ref = stato['chiave']
        r = None
        if che is None and ref:  # poco chiaro: se nemmeno somiglia a quella letta, non c'era
            r = leggi(staff_image=staff_image, staff=staff, config=config); c = prima(r, 'clef')
            if c and c != ref and not possibile(k, c): che = ''
        if che == '' and ref in stato['campioni']:  # manca: si rilegge con l'ultima valida davanti
            nuova = accidenti(k); im, torna, va = incolla(staff_image, k, stato['campioni'][ref][1 if nuova else 0]); q = leggi(staff_image=im, staff=staff, config=config)
            if prima(q, 'clef') == ref and any(map(suona, q)):
                for s in q:
                    if s.coordinates is not None:
                        v = np.asarray(s.coordinates, dtype=float).reshape(-1)
                        if len(v) >= 2: s.coordinates = torna(v[0], v[1])
                j = next(n for n, s in enumerate(q) if suona(s))
                q = [s for n, s in enumerate(q) if n >= j or 'barline' not in s.rhythm]
                if k['spessa'] and not prima(q, 'repeatStart'): q.insert(next(n for n, s in enumerate(q) if suona(s)), EncodedSymbol('repeatStart'))
                arm = prima(q, 'keySignature')
                if nuova and arm not in (None, 'keySignature_0'):  # da qui in poi vale la nuova, chiave compresa
                    k2 = inchiostro(im, [va(float(y)) for y in staff.grid[0].y])
                    if stampata(k2): stato['campioni'][ref] = (ritaglia(im, k2, int(arm.split('_')[1])), stato['campioni'][ref][1])
                    print('Rigo', i + 1, 'armatura nuova:', arm)
                stato['righi'] += 1; stato['chiave'] = [s.rhythm for s in q if s.rhythm.startswith('clef')][-1]
                print('Rigo', i + 1, 'senza chiave: riletto con', ref); return q
        r = r if r is not None else leggi(staff_image=staff_image, staff=staff, config=config); c = prima(r, 'clef')
        if not r: return r
        stato['righi'] += 1
        if che is None and not ref and c and c[5] in 'GF': che = c[5]  # il primo rigo la chiave ce l'ha quasi sempre
        if che and c and c[5] == che:  # stampata, e letta uguale: ci si fida, anche se cambia
            arm = prima(r, 'keySignature'); stato['campioni'][c] = (ritaglia(staff_image, k, int(arm.split('_')[1]) if arm else 0), ritaglia(staff_image, k, 0))
            if ref and c != ref: print('Rigo', i + 1, 'cambio di chiave vero:', c)
        elif (che == '' and ref) or c is None:  # non c'e' e non ho un campione: sposto con un calcolo
            giusta = stato['chiave'] = ref or 'clef_G2'
            if c and c != giusta: print('Rigo', i + 1, 'senza chiave: spostato a', giusta); stato['dubbi'].append(i); return sposta(r, centro(giusta) - centro(c))
            return r
        elif c != ref and (ref or che == ''): print('Rigo', i + 1, 'chiave poco chiara:', c); stato['dubbi'].append(i)
        stato['chiave'] = [s.rhythm for s in r if s.rhythm.startswith('clef')][-1]
        return r
    def parse(debug, righi, *a, **k):
        righi = separa(righi)
        stato['singoli'] = all(len(r.staffs) == 1 and not r.staffs[0].is_grandstaff for r in righi)
        stato['primi'] = [r.staffs[0] for r in righi]
        if pagina_sigle is not None: pagina_sigle.nuova()
        return vero(debug, righi, *a, **k)
    M.parse_staffs, SP.parse_staff_tromr, SP.parse_staff_image = parse, uno, rigo_immagine

def segna(xml):  # i righi incerti e i segni di ripetizione arrivano fino all'app
    xml = ripeti.segna(xml, stato['segni'])
    xml = re.sub(r'(<part id="[^"]*"><measure number="\d+">)(?!<print)', r'\1<print new-system="yes" />', xml)  # homr non segna l'inizio del primo rigo
    p = xml.split('<print new-system="yes" />')
    return p[0] + ''.join(('<print new-system="yes" data-dubbio="1" />' if n in stato['dubbi'] else '<print new-system="yes" />') + t for n, t in enumerate(p[1:]))
