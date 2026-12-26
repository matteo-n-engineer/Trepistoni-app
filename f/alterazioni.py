# Diesis, bemolli e bequadri scritti a mano: homr ne sbaglia parecchi, qui li ricerca un modellino addestrato apposta.
# Guarda solo un po' a sinistra di ogni nota gia' letta: non aggiunge ne' toglie note, corregge l'alterazione.
import cv2, numpy as np
import ritocchi
P, SU, GIU = 16, 8, 12      # la striscia del rigo: pixel per spazio, spazi sopra e sotto la prima riga
SOGLIA = .9                 # quanto dev'essere sicuro che un segno ci sia
PRIMA = 1.7                 # di solito il segno sta un paio di spazi a sinistra della nota
SEGNI = ('#', 'b', 'N')     # le classi del modello dopo "niente"
NOTE = 'CDEFGAB'

def striscia(im, staff):
    """Il rigo raddrizzato, con le righe dritte e sempre alla stessa altezza."""
    p = sorted(staff.grid, key=lambda q: q.x)
    x = np.array([q.x for q in p], float); y = np.array([q.y for q in p], float)
    u = float(np.median((y[:, 4] - y[:, 0]) / 4)); x0, x1 = x[0] - u, x[-1] + u
    xs = x0 + np.arange(int((x1 - x0) / u * P)) * u / P
    cima = np.interp(xs, x, y.mean(1) - 2 * u); r = np.arange(-SU * P, GIU * P) * u / P
    s = cv2.remap(im, np.tile(xs, (len(r), 1)).astype(np.float32), (cima[None] + r[:, None]).astype(np.float32), cv2.INTER_AREA, borderValue=255)
    return s, x0, u

def pulita(s):
    """Carta bianca e inchiostro nero anche in una foto con le ombre."""
    carta = cv2.blur(cv2.dilate(cv2.resize(s, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), np.ones((9, 9), np.uint8)), (15, 15))
    s = s / np.maximum(cv2.resize(carta, (s.shape[1], s.shape[0])), 60).astype(np.float32)
    nero = float(np.percentile(s, 1))
    return (np.clip((s - nero) / max(.2, .97 - nero), 0, 1) * 255).astype(np.uint8)

def senza_righe(s):
    b = (s < 128).astype(np.uint8); r = cv2.dilate(cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, 3 * P), np.uint8)), np.ones((3, 1), np.uint8))
    return b * (1 - r) | cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((int(.45 * P), 1), np.uint8))

def trova(s, note, modello):
    """I segni vicini alle note [(x in spazi, gradino dalla riga di mezzo)]: (x, gradino, sicurezza, segno)."""
    h = cv2.resize(s, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); L = h.shape[1]
    a = np.pad(1 - h.astype(np.float32) / 255, ((0, 0), (32, 32)))
    pieno = cv2.boxFilter(senza_righe(s).astype(np.float32), -1, (P + P // 2, 2 * P))[::2, ::2]
    posti = sorted({(st, x) for nx, g in note for st in range(max(-12, g - 2), min(12, g + 2) + 1)
                    for x in range(max(8, int((nx - PRIMA - 3.5) * 8)) // 3 * 3 + 2, min(L - 8, int((nx - PRIMA + 3.5) * 8)), 3)})
    posti = [(st, x) for st, x in posti if pieno[(SU + 2) * 8 - st * 4, x] > .1]
    if not posti: return []
    v = np.lib.stride_tricks.sliding_window_view(a, (64, 64))
    p = np.concatenate([modello(np.stack([v[(SU + 2) * 8 - st * 4 - 32, x] for st, x in posti[i:i + 256]])[..., None]) for i in range(0, len(posti), 256)])
    q = p[:, 1:].sum(1); out = []
    for i in np.argsort(-q):
        if q[i] < SOGLIA: break
        st, x = posti[i]
        if all(abs(x / 8 - o[0]) >= 1.8 or abs(st - o[1]) > 4 for o in out): out.append((x / 8, st, float(q[i]), SEGNI[int(p[i, 1:].argmax())]))
    return out

def correggi(simboli, image, staff, modello, a_pagina):
    """a_pagina: dalla x di un simbolo a quella sull'immagine. Cambia solo `lift`; ritorna quante note ha corretto."""
    im = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    s, x0, u = striscia(im, staff); s = pulita(s); note = []; mezzo = ritocchi.centro('clef_G2')
    for n in simboli:
        if n.rhythm.startswith('clef'): mezzo = ritocchi.centro(n.rhythm)
        elif 'barline' in n.rhythm or n.rhythm.startswith('repeat'): note.append(None)
        elif n.rhythm.startswith('note') and len(n.pitch) == 2 and n.pitch[0] in NOTE:
            g = NOTE.index(n.pitch[0]) + 7 * int(n.pitch[1])
            note.append((n, g, None if n.image_coordinates is None else (a_pagina(n.image_coordinates) - x0) / u, g - mezzo))
    con_x = [n for n in note if n and n[2] is not None]
    segni = trova(s, [(n[2], n[3]) for n in con_x], modello)
    coppie = sorted((abs(x - px - PRIMA) + 1.5 * abs(g - st), i, k) for i, (px, st, _, _) in enumerate(segni)
                    for k, (_, _, x, g) in enumerate(con_x) if abs(g - st) <= 1 and abs(x - px - PRIMA) + 1.5 * abs(g - st) < 3.5)
    segno, presi = {}, set()
    for _, i, k in coppie:
        if i in presi or id(con_x[k][0]) in segno: continue
        presi.add(i); segno[id(con_x[k][0])] = segni[i][3]
    battuta, prec, cambiate = {}, None, 0
    for t in note:
        if t is None: battuta = {}; continue
        n, g = t[:2]; ora = n.lift
        if id(n) in segno: ora = battuta[g] = segno[id(n)]
        elif g in battuta: ora = battuta[g]                                     # vale fino alla stanghetta
        elif prec and prec[0] == g and 'slurStop' in str(n.slur): ora = prec[1]  # nota legata a quella prima
        if ALTER.get(ora, 0) != ALTER.get(n.lift, 0): n.lift = ora; cambiate += 1
        prec = (g, n.lift)
    return cambiate

ALTER = {'#': 1, '##': 2, 'b': -1, 'bb': -2}
stato = {'acceso': False, 'modello': None}

def installa(SP, apri):
    """Dopo ritocchi.installa. `apri` da' il modello, e si chiama solo se serve; se qualcosa va storto resta la lettura di homr."""
    prima = SP.parse_staff_image
    def rigo(debug, index, staff, image, regions, config, page_to_input_image=None):
        q = prima(debug, index, staff, image, regions, config, page_to_input_image)
        if not stato['acceso'] or not ritocchi.stato['singoli'] or not q or len(staff.grid) < 3: return q
        try:
            if stato['modello'] is None: stato['modello'] = apri()
            o = page_to_input_image((0., 0.))[0]; k = (page_to_input_image((1000., 0.))[0] - o) / 1000
            n = correggi(q, image, staff, stato['modello'], lambda c: (c[0] - o) / k)
            if n: print('Rigo', index, 'alterazioni corrette:', n)
        except Exception as e: print('Alterazioni saltate:', repr(e))
        return q
    SP.parse_staff_image = rigo

def da_sessione(s):
    nome = s.get_inputs()[0].name
    return lambda x: s.run(None, {nome: x.astype(np.float32)})[0]
