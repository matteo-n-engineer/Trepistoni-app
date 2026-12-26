# Controlli che il lettore non puo' fare, perche' legge un rigo per volta: qui i righi si guardano insieme.
# - armatura: un rigo solo che la pensa diversamente da tutti gli altri ha letto male i segni in chiave;
# - legatura di valore a cavallo di due battute: la seconda nota non ripete l'alterazione, e a capo il lettore non puo' saperlo.
from collections import Counter
from homr.transformer.vocabulary import EncodedSymbol

def suona(s): return s.rhythm.startswith(('note', 'rest', 'measureRest'))
def muro(s): return 'barline' in s.rhythm or 'repeat' in s.rhythm or s.rhythm == 'newline'
def in_chiave(n): return {c: '#' for c in 'FCGDAEB'[:max(0, n)]} | {c: 'b' for c in 'BEADGCF'[:max(0, -n)]}
def quinte(s): return int(s.rhythm.split('_')[1])
NATURALE = ('_', '.', '', 'N')

def righi(voce):
    R = [[]]
    for s in voce:
        if s.rhythm == 'newline': R.append([])
        else: R[-1].append(s)
    return [r for r in R if r]

def cambia(r, letto, k):
    """Il rigo letto con un'armatura sbagliata, riscritto con quella giusta."""
    letta, vera = in_chiave(letto), in_chiave(k); note = [s for s in r if s.rhythm.startswith('note') and s.pitch[:1] in list('CDEFGAB')]
    for c in 'CDEFGAB':
        a, b = letta.get(c), vera.get(c); mie = [s for s in note if s.pitch[0] == c]
        if a == b or b and any(s.lift == b for s in mie): continue  # le note le ha gia' lette con l'armatura giusta
        for s in mie:
            if s.lift == a or not a and s.lift in NATURALE: s.lift = b or '_'
    for s in r:
        if s.rhythm.startswith('keySignature'): s.rhythm = 'keySignature_' + str(k)
    return r

def armature(voce):
    """homr scrive l'armatura solo dove cambia: qui riporto quella che vale in ogni rigo e la confronto con le altre."""
    R = righi(voce); K = []; vale = None
    for r in R:
        q = [(i, s) for i, s in enumerate(r) if s.rhythm.startswith('keySignature')]; prima = next((i for i, s in enumerate(r) if suona(s)), len(r))
        if any(i > prima for i, _ in q): return voce  # un cambio scritto in mezzo al rigo: qui la tonalita' cambia davvero
        if q: vale = quinte(q[-1][1])
        K.append(vale)
    viste = [k for k, r in zip(K, R) if k is not None and any(s.rhythm.startswith('note') for s in r)]
    if len(viste) < 4: return voce
    (giusta, n), (_, m) = (Counter(viste).most_common(2) + [(None, 0)])[:2]
    if n <= len(viste) / 2 or m > n / 2: return voce
    G = [giusta if k is not None and k != giusta and k not in K[max(0, i - 1):i] + K[i + 1:i + 2] else k for i, k in enumerate(K)]  # due righi di fila uguali: e' una modulazione
    if G == K: return voce
    out, vale = [], None
    for i, (r, letto, k) in enumerate(zip(R, K, G)):
        if letto != k:
            print('Rigo', i + 1, 'armatura', letto, 'come gli altri:', k)
            r = cambia(r, letto, k)
        r = [s for s in r if not s.rhythm.startswith('keySignature')]
        if k is not None and k != vale:
            r.insert(next((j + 1 for j, s in enumerate(r) if s.rhythm.startswith('clef')), 0), EncodedSymbol('keySignature_' + str(k))); vale = k
        out += r + [EncodedSymbol('newline')]
    return out

def lega(s, cosa):
    p = [x for x in s.slur.split('_') if x and x != '.']
    if cosa not in p: s.slur = '_'.join(sorted(p + [cosa]))

def legature(voce):
    chiave, prima, mezzo = {}, None, []; fatte = 0
    for i, s in enumerate(voce):
        if s.rhythm.startswith('keySignature'): chiave = in_chiave(quinte(s))
        if not suona(s): mezzo.append(s); continue
        nota = s.rhythm.startswith('note') and s.pitch[:1] in 'CDEFGAB' and 'G' not in s.rhythm
        accordo = i and voce[i - 1].rhythm == 'chord' or i + 1 < len(voce) and voce[i + 1].rhythm == 'chord'
        p, m = prima, mezzo; prima, mezzo = (s if nota and not accordo else None), []
        if p is None or prima is None or p.pitch != s.pitch or not any(map(muro, m)): continue
        parte, arriva = 'slurStart' in p.slur, 'slurStop' in s.slur; a_capo = any(x.rhythm == 'newline' for x in m)
        if not (parte and arriva or a_capo and (parte or arriva)): continue
        nudo = chiave.get(s.pitch[0], '_'); alt = '_' if s.lift in NATURALE else s.lift
        if (alt != ('_' if p.lift in NATURALE else p.lift)):
            # ha un'alterazione sua: e' una legatura di frase. A capo invece, con l'arco visto da tutti e due i lati, si e' perso un segno in chiave
            if alt != nudo and not (a_capo and parte and arriva and alt == '_' and p.lift == nudo): continue
            s.lift = p.lift; fatte += 1
        lega(p, 'slurStart'); lega(s, 'slurStop')
    if fatte: print('Alterazioni portate dalla legatura:', fatte)
    return voce
