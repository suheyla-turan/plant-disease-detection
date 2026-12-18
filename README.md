# Bitki Hastalıkları Tespiti

BLM4142 Görüntü İşleme dönem projesi. Bandırma Onyedi Eylül Üniversitesi, Bilgisayar Mühendisliği.
Ceyda Ankara, Ceren Mutlu, Süheyla Melike Turan.

Tek bir yaprak fotoğrafından bitki türünü (13 sınıf) ve hastalığı (28 sınıf) bulan sistem.
Veri: PlantVillage (laboratuvar) + PlantDoc ve PlantWild (saha) birleştirildi.

**Final sistem:** İki hastalık modelinin (ResNet50 ve ConvNeXt-Tiny) olasılıklarının ortalaması alınır. Sonuç, tür modelinin (ResNet50) o bitkiye verdiği olasılıkla çarpılır. Hepsi 320 piksel girişle ve 5 görünümlü test zamanı artırımıyla (TTA) çalışır.

| Model | Saha test makro F1 | Saha test doğruluğu |
|---|---|---|
| Tür modeli (13 sınıf) | 0,917 | %92,2 |
| Hastalık sistemi (28 sınıf) | 0,795 | %81,1 |

## Klasör yapısı

```
PlantDoc_birlesik/        manifest CSV'leri (görseller repoda yok, aşağıya bakın)
ciktilar/                 eğitim sonuçları; 3 final modelin ağırlıkları (best.pt, Git LFS)
demo/                     Flask arayüzü (tarayıcıda fotoğraf yükleyip tahmin alma)
egitim.ipynb              tür ve hastalık modellerini eğiten defter (ortam değişkenleriyle ayarlanır)
bitki_veri.py             Dataset sınıfı ve görüntü işleme fonksiyonları
deneyleri_calistir.ps1    tür modeli deneylerini sırayla çalıştırır
hastalik_calistir.ps1     hastalık modeli deneylerini sırayla çalıştırır
test_final.py             final tür modelinin test değerlendirmesi (TTA dahil)
hastalik_test.py          final hastalık sisteminin doğrulama ve test değerlendirmesi
hastalik_analiz.py        hastalık modeli hata analizi
veri_temizlik_analiz.py   kopya / şüpheli etiket analizi
balance_manifest.py       sınıf dengeli manifest üretimi
deney_defterleri/         her deneyin çalıştırılmış defteri (çıktılarıyla birlikte kayıt)
belgeler/                 rapor (PDF + LaTeX), sunum (Beamer), proje anlatımı
```

## Kurulum

1. **Git LFS ile klonlayın** (model ağırlıkları LFS'te, yaklaşık 300 MB):
   ```
   git lfs install
   git clone https://github.com/suheyla-turan/plant-disease-detection.git
   cd plant-disease-detection
   ```
   `ciktilar/.../best.pt` dosyaları birkaç yüz baytlık metin dosyası olarak geldiyse `git lfs pull` çalıştırın.

2. **Paketleri kurun** (Python 3.12 ile denendi). GPU için PyTorch'u önce [pytorch.org](https://pytorch.org) komutuyla kurun, sonra:
   ```
   pip install -r requirements.txt
   ```

3. **Veri setini yerleştirin.** Birleştirilmiş veri setinin `train`, `val` ve `test` klasörlerini repodaki `PlantDoc_birlesik/` klasörünün içine koyun:
   ```
   PlantDoc_birlesik/
     manifest.csv, manifest_tur_1500.csv, manifest_hastalik_500.csv, ...   (repoda var)
     train/<tür>__<hastalık>/*.jpg
     val/<tür>__<hastalık>/*.jpg
     test/<tür>__<hastalık>/*.jpg
   ```
   Manifest dosyalarındaki `path` sütunu bu klasörlere göre yazılmıştır. Veri setinin ayrıntıları: [PlantDoc_birlesik/BILGI.md](PlantDoc_birlesik/BILGI.md).

Tüm komutlar repo kök klasöründen çalıştırılır.

## Demo

```
cd demo
python uygulama.py
```
Windows'ta `demo/baslat.bat` dosyasına çift tıklamak da yeterli. Tarayıcıda http://127.0.0.1:5000 açılır. Fotoğraf yükleyebilir ya da test bölümünden örnek seçebilirsiniz. Örnek seçmek için veri setinin yerleştirilmiş olması gerekir. Fotoğraflar bilgisayardan dışarı gönderilmez.

## Değerlendirme (eğitim gerekmez)

```
python test_final.py      # tür modeli: ciktilar/species_manifest_tur_1500_guclu_aug+res320/
python hastalik_test.py   # hastalık sistemi: ciktilar/hastalik_final_test/
```

## Yeniden eğitim

`egitim.ipynb` ortam değişkenleriyle ayarlanır:

| Değişken | Anlamı | Örnek |
|---|---|---|
| `MODE` | `species` (tür) veya `disease` (hastalık) | `disease` |
| `MANIFEST` | kullanılacak manifest | `manifest_hastalik_500.csv` |
| `EXP` | deney; `+` ile birleştirilir | `guclu_aug+res320+convnext` |
| `RUN_TEST` | `0` ise test bölümüne bakılmaz | `0` |

Final modeller şu ayarlarla eğitildi:
- Tür: `MODE=species MANIFEST=manifest_tur_1500.csv EXP=guclu_aug+res320`
- Hastalık (ResNet50): `MODE=disease MANIFEST=manifest_hastalik_500.csv EXP=guclu_aug+res320`
- Hastalık (ConvNeXt-Tiny): `MODE=disease MANIFEST=manifest_hastalik_500.csv EXP=guclu_aug+res320+convnext`

Deneylerin hepsini sırayla çalıştırmak için `deneyleri_calistir.ps1` ve `hastalik_calistir.ps1` kullanılabilir. Bu betikler kaldığı yerden devam eder. Sonuçlar `ciktilar/` altına yazılır; yeniden eğitim mevcut `best.pt` dosyalarının üzerine yazar.

Model seçimi yalnızca doğrulama bölümünün saha (wild) görüntülerindeki makro F1 ile yapılmıştır; test bölümü hiçbir seçimde kullanılmamıştır.
