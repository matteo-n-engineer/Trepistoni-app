# Due righi uniti dalla graffa (pianoforte, duetti): homr li legge insieme, e ha posto per una sola armatura. Se sul foglio sono diverse
# (Arban, pagina 68: cinque bemolli sopra, sette diesis sotto) uno dei due righi prende le alterazioni dell'altro.
# Qui l'inizio di ogni rigo si rilegge da solo; solo se le armature non sono uguali si rilegge tutto il rigo, e valgono le alterazioni lette li'.
import copy, coerenza
from difflib import SequenceMatcher
stato = {'acceso': False}  # la casella «Parti a doppio rigo»: spenta, la lettura resta quella di homr e non dura di piu'
INIZIO = 14  # spazi del rigo: chiave, sette segni e metro ci stanno

def sotto(s): return s.position.startswith('lower')
def nota(s): return s.rhythm.startswith('note') and s.pitch[:1] in tuple('CDEFGAB')
def arm(r):
    """L'armatura con cui comincia un rigo; None se non c'e' o non si capisce."""
    for s in r or []:
        if s.rhythm.startswith('keySignature'): return coerenza.quinte(s)
        if coerenza.suona(s): break
    return None

def correggi(r, soli, K):
    """r e' la lettura dei due righi insieme, soli le letture di ognuno per conto suo, K le due armature. Altezze e durate restano quelle di r."""
    testa = next(s for s in r if s.rhythm.startswith('keySignature')); letto = arm(r)
    for giu, (solo, k) in enumerate(zip(soli, K)):
        mie = [s for s in r if nota(s) and sotto(s) == bool(giu)]; sue = [s for s in solo if nota(s)]
        coerenza.cambia(mie, letto, k)  # per le note che non ritrovo nell'altra lettura
        for a, b, n in SequenceMatcher(None, [s.pitch for s in mie], [s.pitch for s in sue], autojunk=False).get_matching_blocks():
            for s, t in zip(mie[a:a + n], sue[b:b + n]): s.lift = t.lift
    testa.rhythm = f'keySignature_{K[0]}_{K[1]}'  # homr butta i segni uguali a quelli di prima: con le due armature nello stesso nome il confronto torna
    return r

def controlla(r, leggi):
    """leggi(quale rigo, solo l'inizio) torna la lettura di un rigo da solo."""
    if arm(r) is None or sum(s.rhythm.startswith('keySignature') for s in r) > 1: return r  # un cambio in mezzo al rigo: non so chi riguarda
    K = [arm(leggi(i, True)) for i in (0, 1)]
    if None in K or K[0] == K[1]: return r
    soli = [leggi(i, False) for i in (0, 1)]
    if [arm(q) for q in soli] != K: return r  # le due letture non sono d'accordo: meglio non toccare
    print('Armature diverse nei due righi:', *K); return correggi(r, soli, K)

def scrittura():
    """homr mette nel MusicXML un'armatura per tutti e due i righi, anche se il formato ne prevede una per rigo: qui impara a farlo."""
    from homr.music_xml import builder, passes, model as m
    vera, segni = builder.PartBuilder.on_key, passes.add_accidentals
    def on_key(self, group, i):
        k = group.symbols[0].rhythm.split('_')[1:]
        if len(k) < 2: return vera(self, group, i)
        for n, f in enumerate(k, 1): self.measure.items.append(m.Key(int(f), staff=n, time=self.time))
    def alterazioni(part):
        """I segni stampati accanto alle note dipendono dall'armatura del proprio rigo: si cercano un rigo per volta."""
        if not any(isinstance(x, m.Key) and x.staff for b in part.measures for x in b.items): return segni(part)
        for n in (1, 2):
            q = copy.copy(part); q.measures = []
            for b in part.measures:
                c = copy.copy(b); c.items = [x for x in b.items if getattr(x, 'staff', None) in (None, n)]; q.measures.append(c)
            segni(q)
    builder.PartBuilder.on_key = on_key; passes.PASSES[passes.PASSES.index(segni)] = alterazioni
