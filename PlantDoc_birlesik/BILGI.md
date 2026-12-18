# PlantDoc Birleşik Veri Seti

PlantDoc'taki 28 sınıf (13 bitki türü) için PlantDoc, PlantVillage (color) ve PlantWild v1 birleştirildi.

- **Klasör yapısı:** `train|val|test/<tür>__<hastalık>/<kaynak>_<no>.jpg`
- **manifest.csv:** Her görselin tür, hastalık, kaynak, `domain` (lab = PlantVillage, wild = gerçek ortam) ve orijinal klasör adı bilgisini içerir.
- **Görsel boyutu:** Uzun kenarı 512 pikselden büyük görseller 512 piksele küçültüldü. PlantVillage görselleri zaten 256×256.

| | train | val | test | toplam |
|---|---|---|---|---|
| lab (PlantVillage) | 30.645 | 3.843 | 3.828 | 38.316 |
| wild (PlantDoc + PlantWild) | 6.754 | 803 | 847 | 8.404 |

## Temizlik
- Aynı görselin farklı etiketlerle tekrar ettiği 444 kayıt atıldı. Bunlar kaynak setlerdeki etiket hataları. Örneğin aynı fotoğraf hem "potato early blight" hem "tomato early blight" klasöründe yer alıyordu.
- Aynı etiketli 289 tekrarın her birinden tek kopya bırakıldı.
- Test görsellerinin kopyası olan 228 train/val görseli atıldı (pHash Hamming ≤ 4). Bunların çoğu PlantWild içinde bulunan PlantDoc test görselleriydi.
- PlantDoc'un orijinal test seti tamamen test bölümünde. PlantVillage ve PlantWild görselleri %80 train, %10 val, %10 test olarak bölündü.

## Bilinmesi gerekenler
- **tomato__spider_mites** sınıfında neredeyse hiç gerçek ortam görseli yok: train'de 2 tane, test'te 0. Bu sınıf pratikte yalnızca laboratuvar görsellerinden oluşuyor.
- Web'den toplanmış "wild" görsellerin bir kısmı yaprak değil. Meyve, dal ya da stok fotoğraf filigranlı görseller var; örneğin "bell_pepper__healthy" klasöründe kırmızı biber fotoğrafı bulunuyor. Etiketleri yanlış değil, ama yaprak odaklı bir model için gürültü oluşturuyorlar.
- Raporlanacak asıl başarı ölçütü **test + domain=wild** olmalı.
