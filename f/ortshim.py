"""Fa finta di essere onnxruntime e passa il lavoro a onnxruntime-web."""
import os, numpy as np, js
from pyodide.ffi import run_sync, to_js
class OrtValue:
    def __init__(self, t): self.t = t
    @staticmethod
    def ortvalue_from_numpy(a, *_): return OrtValue(_ten(a))
    def numpy(self):
        d = self.t.data
        a = d.to_py() if d.length else []
        return np.asarray(a, dtype=_NP[self.t.type]).reshape(list(self.t.dims.to_py()))
_NP = {"float32": np.float32, "int64": np.int64, "int32": np.int32, "bool": np.bool_}
def _ten(a):
    a = np.ascontiguousarray(a)
    if a.dtype == np.float64: a = a.astype(np.float32)
    return js.mkTensor(str(a.dtype), to_js(a.ravel()), to_js(list(a.shape)))
class _B:
    def __init__(self, s): self.s, self.i, self.o, self.r = s, {}, [], []
    def bind_cpu_input(self, n, a): self.i[n] = _ten(a)
    def bind_ortvalue_input(self, n, v): self.i[n] = v.t
    def bind_output(self, n, *_):
        if n not in self.o: self.o.append(n)
    def get_outputs(self): return self.r
class _N:
    def __init__(self, n): self.name = n
class InferenceSession:
    def __init__(self, path, providers=None, sess_options=None, **k):
        self.s = run_sync(js.openModel(os.path.basename(path)))
    def close(self): run_sync(js.closeModel(self.s))
    def get_providers(self): return ["CPUExecutionProvider"]
    def get_inputs(self): return [_N(n) for n in self.s.inputNames.to_py()]
    def get_outputs(self): return [_N(n) for n in self.s.outputNames.to_py()]
    def io_binding(self): return _B(self)
    def _go(self, feeds, names):
        o = js.Object.new()
        for k, v in feeds.items(): setattr(o, k, v)
        r = run_sync(js.runModel(self.s, o))
        return [OrtValue(getattr(r, n)) for n in names]
    def run_with_iobinding(self, iobinding): iobinding.r = self._go(iobinding.i, iobinding.o)
    def run(self, names, feeds, *_):
        names = names or [n.name for n in self.get_outputs()]
        return [v.numpy() for v in self._go({k: _ten(v) for k, v in feeds.items()}, names)]
def get_available_providers(): return ["CPUExecutionProvider"]
class SessionOptions: pass
