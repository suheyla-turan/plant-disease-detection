"""Doğrulama saha fotoğraflarında: arayüz hesabı raporla aynı mı, skor ne kadar güvenilir?"""
import json, time, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.metrics import f1_score
import model as M
K = Path(__file__).resolve().parent; R = K.parent / "PlantDoc_birlesik"
d = pd.read_csv(R / "manifest_hastalik_500.csv"); d = d[(d.split == "val") & (d.domain == "wild")]
P = []; t0 = time.time()
for p in d.path:
    P.append(M.tahmin(Image.open(R / p).convert("RGB"))["son"])
P = np.array(P); y = d.label.map(M.HASTALIK.index).values; h = P.argmax(1); s = P.max(1); ok = h == y
print("F1", round(f1_score(y, h, labels=np.unique(y), average="macro"), 4), "doğruluk", round(ok.mean(), 4), "sn/foto", (time.time() - t0) / len(d))
out = []
for a, b in [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
    k = (s >= a) & (s < b); out.append({"alt": a, "ust": b, "n": int(k.sum()), "dogru": int(ok[k].sum())}); print(out[-1], ok[k].mean())
(K / "kalibrasyon.json").write_text(json.dumps(out))
