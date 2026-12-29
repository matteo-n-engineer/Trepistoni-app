// Esegue homr (https://github.com/liebharc/homr, AGPL-3.0) senza modifiche al suo codice, dentro Pyodide.
import {loadPyodide} from './py/pyodide.mjs';
import * as ort from './ort/ort.wasm.min.mjs';
const VER=new URL(import.meta.url).search,st={},B=new URL('./',import.meta.url).href,say=(k,v)=>postMessage({[k]:v}),of=self.fetch.bind(self);
let got=0,need=0,MAN,py,rigo=0,seg=0,nseg=0,last='',lite=false,mano=false,H=[],WB;
// tutto passa da qui: conta i byte e tiene una copia sul telefono per la volta dopo
async function get(u){
  let c=null;try{c=await caches.open('foto-1');const h=await c.match(u);if(h){const b=await h.arrayBuffer();got+=b.byteLength;say('dl',[got,need]);return b}}catch{c=null}
  const r=await of(u);if(!r.ok)throw Error(`Non riesco a scaricare ${u.split('/').pop()} (${r.status})`);
  const p=[],rd=r.body.getReader();let n=0;for(;;){const{done,value}=await rd.read();if(done)break;p.push(value);n+=value.length;got+=value.length;say('dl',[got,need])}
  const b=new Uint8Array(n);let o=0;for(const q of p){b.set(q,o);o+=q.length}
  try{if(c)await c.put(u,new Response(b))}catch{}
  return b.buffer}
self.fetch=async(u,...a)=>{u=String(u?.url||u);if(!u.startsWith(B))return of(u,...a);return new Response(await get(u),{headers:{'content-type':u.endsWith('.wasm')?'application/wasm':u.endsWith('.json')?'application/json':'application/octet-stream'}})};
self.dici=t=>say('stage',t);
self.contaRigo=()=>say('stage','Leggo le note, rigo '+(++rigo)); // un rigo puo' passare dal lettore piu' volte: si conta qui, non a ogni lettura
const tick=(k,t)=>{st[k]=(st[k]||0)+performance.now()-t};
self.mkTensor=(t,d,s)=>new ort.Tensor(t,d,s);
self.openModel=async n=>{const m=MAN[n];if(!m)throw Error('Manca il modello '+n);let t=performance.now();
  let b=new Uint8Array(m.size),o=0;for(const p of m.parts){const q=new Uint8Array(await get(B+p));b.set(q,o);o+=q.length}
  tick('scarica',t);t=performance.now();const s=await ort.InferenceSession.create(b,{executionProviders:['wasm']});b=null;s._n=n.split('_')[0];tick('apri modelli',t);return s};
// i riquadri si dividono tra piu' aiutanti, uno per core
const ask=(w,m,t)=>new Promise((ok,no)=>{w.onmessage=({data:d})=>d.err?no(Error(d.err)):ok(d);w.onerror=e=>no(Error(e.message||'aiutante fermo'));w.postMessage(m,t||[])});
self.segStart=async n=>{nseg=n;seg=0;const c=navigator.hardwareConcurrency||1,g=navigator.deviceMemory||4,k=lite?1:c>=8&&g>=8?3:c>=2&&g>=6?2:1,t=performance.now();
  const name=Object.keys(MAN).find(x=>x.startsWith('segnet')),m=MAN[name],b=new Uint8Array(m.size);let o=0;for(const p of m.parts){const q=new Uint8Array(await get(B+p));b.set(q,o);o+=q.length}tick('scarica',t);
  const u=performance.now();H=Array.from({length:k},()=>new Worker(new URL('./seg.mjs',import.meta.url),{type:'module'}));await Promise.all(H.map(w=>ask(w,{model:b.buffer,wasm:WB})));tick('apri modelli',u);say('core',k);return 2*k};
self.segBatch=async(x,n)=>{const t=performance.now(),S=3*320*320,out=new Float32Array(n*6*320*320);let i=0;
  await Promise.all(H.map(async w=>{while(i<n){const j=i++,p=x.slice(j*S,j*S+S),d=await ask(w,{i:j,x:p},[p.buffer]);out.set(d.y,j*6*320*320);say('stage',`Cerco i righi, riquadro ${++seg} di ${nseg}`)}}));tick('segnet',t);return out};
self.segStop=()=>{H.forEach(w=>w.terminate());H=[]};
self.closeModel=s=>s.release();
self.runModel=async(s,f)=>{const t=performance.now();const r=await s.run(f);tick(s._n,t);return r};
const log=x=>{last=x;const m=x.match(/^Righi da leggere: (\d+)/);if(m)say('righi',+m[1]);if(/Error|Traceback|Accordi/.test(x)){say('log',x);console.log(x)}};
async function prep(){const T1=performance.now();
  MAN=await(await of(B+'modelli.json')).json();need=Object.values(MAN).reduce((s,m)=>s+(m.mano&&!mano?0:m.size),0)+57e6;
  say('stage','Scarico il lettore');ort.env.wasm.numThreads=self.crossOriginIsolated?Math.min(4,navigator.hardwareConcurrency||1):1;
  ort.env.wasm.wasmPaths={mjs:B+'ort/ort-wasm-simd-threaded.mjs'};WB=ort.env.wasm.wasmBinary=await get(B+'ort/ort-wasm-simd-threaded.wasm');
  py=await loadPyodide({indexURL:B+'py/',stdout:log,stderr:log});
  await py.loadPackage(['numpy','opencv-python','pillow','typing-extensions'],{messageCallback(){}});
  py.unpackArchive(await get(B+'homr.zip'),'zip',{extractDir:py.runPython('import site;site.getsitepackages()[0]')});
  py.FS.writeFile('/home/pyodide/ortshim.py',new Uint8Array(await get(B+'ortshim.py'+VER)));
  for(const f of['ripeti.py','terzine.py','soloaccordi.py','ritocchi.py','sigle.py','velocita.py','corone.py','salti.py','finali.py','coerenza.py','duerighi.py','alterazioni.py','sigle.json','segni.json'])py.FS.writeFile('/home/pyodide/'+f,new Uint8Array(await get(B+f+VER)));
  await py.runPythonAsync(`
import sys,types
sys.path.insert(0,'/home/pyodide')
import ortshim
sys.modules['onnxruntime']=ortshim
for n in ('rapidocr','rapidocr.utils','rapidocr.utils.output','pypdfium2','requests'): sys.modules[n]=types.ModuleType(n)
sys.modules['rapidocr'].RapidOCR=None; sys.modules['rapidocr.utils.output'].RapidOCROutput=None
from homr import main as M
from homr.music_xml_generator import XmlGeneratorArguments
import homr.segmentation.inference_segnet as SG
import math, numpy as np, js, xml.etree.ElementTree as ET
from pyodide.ffi import run_sync, to_js
class Seg:
    def run(self, x):
        n = x.shape[0]
        return np.asarray(run_sync(js.segBatch(to_js(np.ascontiguousarray(x, dtype=np.float32).ravel()), n)).to_py(), dtype=np.float32).reshape(n, 6, 320, 320)
_e = SG.extract
def _extract(im, *a, **k):
    h, w = im.shape[:2]
    k['batch_size'] = run_sync(js.segStart(math.ceil(max(h, 320) / 320) * math.ceil(max(w, 320) / 320)))
    SG._segnet_inference = Seg()
    try: return _e(im, *a, **k)
    finally:
        js.segStop(); SG._segnet_inference = None
M.extract = _extract
import ritocchi, duerighi, alterazioni, sigle, salti, corone, finali, json, homr.staff_parsing as SP
_pagina = sigle.Pagina(); _lettore = _scritte = _mano = None
def _apri():
    global _lettore, _scritte
    if _lettore is None:
        t = json.load(open('/home/pyodide/sigle.json')); L = sigle.Lettore(ortshim.InferenceSession('sigle.onnx'), t)
        _scritte = salti.Scritte(L, t, json.load(open('/home/pyodide/segni.json'))); _lettore = L
    return _lettore
ritocchi.installa(M, SP, _pagina, _apri)
alterazioni.installa(SP, lambda: alterazioni.da_sessione(ortshim.InferenceSession('alterazioni.onnx')))
_uno = SP.parse_staff_tromr
def _conta(*a, **k): js.contaRigo(); return _uno(*a, **k)
SP.parse_staff_tromr = _conta
_times = None
def lettore_sigle(mano):
    """Per i fogli a mano c'e' un lettore addestrato apposta; se non si apre, resta quello di sempre."""
    global _mano
    if mano and _mano is None:
        try: _mano = sigle.Lettore(ortshim.InferenceSession('sigle-mano.onnx'), json.load(open('/home/pyodide/sigle.json')))
        except Exception as e: print('Error, lettore a mano saltato:', e)
    return _mano if mano and _mano is not None else _lettore
def intero(x):
    """Un'aggiunta che rompe il file si butta: ET.fromstring si ferma e restano le note di prima."""
    ET.fromstring(x); return x
def leggi(prima, mano=False, due=False):
    global _times
    if prima: _times = None; ritocchi.azzera()
    ritocchi.pagina(); alterazioni.stato['acceso'] = mano  # addestrato sulla scrittura a mano: gli stampati non li tocca
    duerighi.stato['acceso'] = due  # rilegge i righi uniti: costa tempo, quindi solo a richiesta
    c = M.ProcessingConfig(False, False, False, False, -1, False, False, False, False)
    f = M.process_image('/home/pyodide/foto.jpg', c, XmlGeneratorArguments(None, None, None), _times)
    _times = M.last_time_signatures(ET.parse(f).getroot())
    x = ritocchi.segna(open(f).read())
    try: corone.leggi(_pagina); x = intero(corone.scrivi(x, _pagina, ritocchi.stato['scala']))
    except Exception as e: print('Corone saltate:', e)
    try:
        js.dici('Cerco salti e accordi'); _apri()
        if salti.leggi(_scritte, _pagina): x = intero(salti.scrivi(x, _pagina, ritocchi.stato['scala']))
    except Exception as e: print('Salti saltati:', e)
    try:
        finali.leggi(_scritte, _pagina); x = intero(finali.scrivi(x, _pagina, ritocchi.stato['scala']))
    except Exception as e: print('Finali saltati:', e)
    try:  # gli accordi sono un di piu': se qui va storto qualcosa, le note restano
        if _pagina.leggi(lettore_sigle(mano)): x = intero(sigle.scrivi(x, _pagina, ritocchi.stato['scala']))
    except Exception as e: print('Accordi saltati:', e)
    try: x = intero(sigle.riquadri(x, _pagina, ritocchi.stato['scala']))
    except Exception as e: print('Riquadri saltati:', e)
    return x
`);st['avvio']=performance.now()-T1}
onmessage=async e=>{let xml=null,err=null;const t=performance.now();for(const k in st)delete st[k];got=0;try{
  mano=!!e.data.mano;if(!py)await prep();rigo=seg=0;lite=!!e.data.lite;py.FS.writeFile('/home/pyodide/foto.jpg',new Uint8Array(e.data.foto));say('stage','Guardo la foto');
  const l=performance.now();xml=await py.runPythonAsync(`leggi(${e.data.prima===false?'False':'True'}, ${mano?'True':'False'}, ${e.data.due?'True':'False'})`);st['lettura']=performance.now()-l}
  catch(x){err=String(x.message||x).trim().split('\n').slice(-4).join('\n')||last}
  const r={};for(const k in st)r[k]=Math.round(st[k]/100)/10;
  postMessage({fine:{xml,err,ultimo:last,tempi:r,totale:Math.round((performance.now()-t)/100)/10,thread:ort.env.wasm.numThreads,mb:Math.round(got/1e6)}})};
