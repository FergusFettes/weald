"""share per class so top height at 60 meets the table (bisection on log share, 7 steps; share 1 if even 1 falls short)."""
import json, os, subprocess, sys
name = sys.argv[1]
C = json.load(open(os.path.expanduser("classes.json")))[name]
def h60(gs):
    env = os.environ | {"T_MEAN": "9", "K": "8", "GYC": str(gs), "FIT": '{"share":0.62}', "OMP_NUM_THREADS": "1"}
    o = subprocess.run(["uv", "run", "python", "bench_box/stand_total.py", C["kind"], "1", str(C["planted"])], env=env, capture_output=True, text=True).stdout
    return json.loads(o.strip().splitlines()[-1])["at"]["60"]["top_h"]
lo, hi, h = 0.02, 1.0, h60(1.0)
if h < C["h60"]:
    print(json.dumps({"name": name, "gyc": 1.0, "h60": h, "want": C["h60"]})); sys.exit()
for _ in range(7):
    mid = (lo * hi) ** 0.5; h = h60(mid)
    lo, hi = (mid, hi) if h < C["h60"] else (lo, mid)
gs = (lo * hi) ** 0.5
print(json.dumps({"name": name, "gyc": round(gs, 4), "h60": h60(gs), "want": C["h60"]}))
