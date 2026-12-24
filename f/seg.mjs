// Aiutante: cerca i simboli in un riquadro alla volta, su un core tutto suo.
import * as ort from './ort/ort.wasm.min.mjs';
let s;onmessage=async({data:d})=>{try{
  if(d.model){ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths={mjs:new URL('./ort/ort-wasm-simd-threaded.mjs',import.meta.url).href};ort.env.wasm.wasmBinary=d.wasm;s=await ort.InferenceSession.create(new Uint8Array(d.model),{executionProviders:['wasm']});return postMessage({pronto:1})}
  const r=await s.run({input:new ort.Tensor('float32',d.x,[1,3,320,320])}),y=r.output.data.slice();postMessage({i:d.i,y},[y.buffer])}
  catch(e){postMessage({err:String(e.message||e)})}};
