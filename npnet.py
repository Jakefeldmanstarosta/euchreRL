"""NumPy version of the policy/value net, so analysis runs without PyTorch.
Loads a saved PyTorch state dict (.pt zip) with a restricted unpickler."""
import zipfile, pickle, collections
import numpy as np

_DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'LongStorage': np.int64}

def load_state_dict(path):
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split('/')[0]
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
            if mod == 'torch._utils' and name == '_rebuild_tensor_v2':
                def rebuild(storage, offset, size, stride, *a):
                    buf, dt = storage
                    arr = np.frombuffer(buf, dtype=dt)
                    return np.lib.stride_tricks.as_strided(arr[offset:], shape=size,
                                                           strides=[s * arr.itemsize for s in stride]).copy()
                return rebuild
            if mod == 'torch' and name in _DT: return name
            raise pickle.UnpicklingError(f"blocked {mod}.{name}")
        def persistent_load(self, pid):
            _, stype, key, loc, n = pid
            return (z.read(f"{root}/data/{key}"), _DT[stype])
    return U(z.open(f"{root}/data.pkl")).load()

class NPNet:
    def __init__(self, path):
        sd = load_state_dict(path)
        self.W = [(sd[f'body.{i}.weight'].T.copy(), sd[f'body.{i}.bias']) for i in (0, 2, 4)]
        self.pw, self.pb = sd['pi.weight'].T.copy(), sd['pi.bias']
        self.vw, self.vb = sd['v.weight'].T.copy(), sd['v.bias']
    def __call__(self, x, mask):
        z = x
        for w, b in self.W: z = np.maximum(z @ w + b, 0)
        logits = z @ self.pw + self.pb
        logits = np.where(mask, logits, -1e9)
        return logits, (z @ self.vw + self.vb)[:, 0]

def nn_act_batch(net, games, memory=True):
    obs, masks, refs = zip(*[g.observe(memory) for g in games])
    x = np.stack(obs); m = np.stack(masks)
    logits, v = net(x, m)
    return logits.argmax(-1), logits, v, refs
