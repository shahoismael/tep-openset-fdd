import sys, os
print("python", sys.version.split()[0])
for m in ["numpy", "pandas", "sklearn", "torch", "scipy", "matplotlib"]:
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", e)
try:
    import torch
    print("cuda", torch.cuda.is_available())
except Exception:
    pass
d = str(__import__("pathlib").Path(__file__).resolve().parent / "data" / "tep_extended")
for f in os.listdir(d):
    p = os.path.join(d, f)
    print("data:", f, os.path.getsize(p) if os.path.isfile(p) else "dir")
