# Veri

Ses dosyaları boyutları büyük olduğu için Git'e **eklenmez**. Her ekip üyesi
veri setini kendi bilgisayarına indirir ve şu düzende yerleştirir:

```
data/raw/
├── street/   # Şehir merkezi / cadde
├── forest/   # Orman / doğa
├── office/   # Ofis
├── home/     # Ev
└── metro/    # Metro istasyonu
```

Klasör adları `src/soundscape/config.py` içindeki `CLASSES` anahtarlarıyla birebir aynı olmalıdır.

## Veri seti

<!-- 1. Kişi: veri seti seçilince doldurulacak -->
- **Kaynak:** _belirlenecek_ (adaylar: TAU Urban Acoustic Scenes / DCASE, ESC-50, Freesound)
- **Lisans:** _belirlenecek_
- **İndirme:** _belirlenecek_
- **Etiket eşlemesi:** _kaynaktaki hangi etiketlerin bizim 5 sınıfımızdan hangisine karşılık geldiği_

`data/processed/` klasörü, işlem hattının ürettiği önbelleğe alınmış özellikler (ör. `.npy` dosyaları) içindir.
