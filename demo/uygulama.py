"""Yerel demo: http://127.0.0.1:5000  (fotoğraflar bilgisayardan çıkmaz, kaydedilmez)"""
import base64, io, json, threading, time, webbrowser, sys
from pathlib import Path
import numpy as np, pandas as pd
from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps

print("Modeller yükleniyor, 10-20 saniye sürebilir...", flush=True)
import model as M

K = Path(__file__).resolve().parent; R = K.parent / "PlantDoc_birlesik"
d = pd.read_csv(R / "manifest_hastalik_500.csv")
TEST = d[(d.split == "test") & (d.domain == "wild")].reset_index(drop=True)
KAL = json.loads((K / "kalibrasyon.json").read_text())
TUR = dict(apple="Elma", bell_pepper="Biber", blueberry="Yaban mersini", cherry="Kiraz", corn="Mısır", grape="Üzüm",
           peach="Şeftali", potato="Patates", raspberry="Ahududu", soybean="Soya", squash="Kabak", strawberry="Çilek", tomato="Domates")
HAS = dict(healthy="Sağlıklı", cedar_apple_rust="Sedir elma pası", scab="Karaleke", bacterial_spot="Bakteriyel leke",
           common_rust="Yaygın pas", gray_leaf_spot="Gri yaprak lekesi", northern_leaf_blight="Kuzey yaprak yanıklığı",
           black_rot="Siyah çürüklük", early_blight="Erken yanıklık", late_blight="Geç yanıklık", powdery_mildew="Külleme",
           leaf_mold="Yaprak küfü", mosaic_virus="Mozaik virüsü", septoria_leaf_spot="Septoria yaprak lekesi",
           spider_mites="Kırmızı örümcek", yellow_leaf_curl_virus="Sarı yaprak kıvırcıklığı")


def ad(c):
    t, h = c.split("__"); return {"tur": TUR[t], "hastalik": HAS[h], "saglikli": h == "healthy"}


ADLAR = [ad(c) for c in M.HASTALIK]; assert set(M.TUR) == set(TUR)
app = Flask(__name__); app.config["MAX_CONTENT_LENGTH"] = 25 * 2**20
kilit = threading.Lock()


def jpg(im, n):
    im = im.copy(); im.thumbnail((n, n)); b = io.BytesIO(); im.save(b, "JPEG", quality=88); return b


@app.get("/")
def ana(): return send_file(K / "arayuz.html")


@app.get("/ornekler")
def ornekler():
    # her sınıftan en fazla bir tane, tamamen rastgele: iyi sonuç verenler seçilmez
    s = TEST.sample(frac=1).drop_duplicates("label").head(8)
    return jsonify([int(i) for i in s.index])


@app.get("/foto/<int:i>")
def foto(i):
    if i >= len(TEST): return "", 404
    b = jpg(Image.open(R / TEST.path[i]).convert("RGB"), 240 if "k" in request.args else 1000); b.seek(0)
    return send_file(b, "image/jpeg")


@app.post("/tahmin")
def tahmin():
    gercek = None
    try:
        if "dosya" in request.files:
            im = ImageOps.exif_transpose(Image.open(request.files["dosya"].stream)).convert("RGB")
        else:
            i = int(request.form["ornek"]); im = Image.open(R / TEST.path[i]).convert("RGB"); gercek = TEST.label[i]
    except Exception:
        return jsonify(hata="Bu dosya fotoğraf olarak açılamadı. JPG, PNG veya WebP dene."), 400
    with kilit:
        t0 = time.perf_counter(); o = M.tahmin(im); sure = time.perf_counter() - t0
    son = o["son"]; sira = np.argsort(-son)[:3]; s = float(son[sira[0]])
    kal = next(k for k in KAL if k["alt"] <= s < k["ust"])
    return jsonify(
        sure=sure, skor=s, kal=kal,
        ilk3=[{**ADLAR[i], "son": float(son[i]), "cnx": float(o["cnx"][i]), "res": float(o["res"][i]),
               "t": float(o["tur"][M.TUR_OF[i]])} for i in sira],
        turler=[{"ad": TUR[M.TUR[i]], "p": float(o["tur"][i])} for i in np.argsort(-o["tur"])[:3]],
        gorunum=[{"ad": a, "img": "data:image/jpeg;base64," + base64.b64encode(jpg(g, 220).getvalue()).decode(),
                  **ADLAR[int(p.argmax())], "p": float(p.max())} for a, g, p in zip(M.GORUNUM, o["gorseller"], o["tekil"])],
        onizleme="data:image/jpeg;base64," + base64.b64encode(jpg(im, 1000).getvalue()).decode(),
        gercek=None if gercek is None else {**ad(gercek), "dogru": M.HASTALIK[sira[0]] == gercek})


@app.errorhandler(413)
def buyuk(e): return jsonify(hata="Dosya 25 MB'tan büyük. Daha küçük bir fotoğraf seç."), 413


if __name__ == "__main__":
    M.tahmin(Image.new("RGB", (400, 400)))  # ilk tahmin yavaş olmasın
    print("Hazır: http://127.0.0.1:5000   (kapatmak için bu pencereyi kapat)", flush=True)
    if "--sessiz" not in sys.argv: threading.Timer(1, webbrowser.open, ["http://127.0.0.1:5000"]).start()
    app.run("127.0.0.1", 5000, threaded=True)
