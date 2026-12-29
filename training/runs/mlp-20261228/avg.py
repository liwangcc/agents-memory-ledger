"""The mean of adapters, tensor by tensor. python avg.py <out.safetensors> <a.safetensors> <b.safetensors> ..."""
import sys, hashlib, numpy as np; from pathlib import Path; from safetensors.numpy import load_file, save_file
out, *some = sys.argv[1:]; ds = [load_file(p) for p in some]; assert all(d.keys() == ds[0].keys() for d in ds) and all(v.dtype == np.float32 for v in ds[0].values())
Path(out).parent.mkdir(parents=True, exist_ok=True); save_file({k: np.mean([d[k].astype(np.float64) for d in ds], 0).astype(np.float32) for k in ds[0]}, out); print(hashlib.sha256(Path(out).read_bytes()).hexdigest(), Path(out).stat().st_size)
