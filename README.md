# 🎧 SoundScape AI

[![Testler](https://github.com/ElifZeynepSungur/soundscape/actions/workflows/tests.yml/badge.svg)](https://github.com/ElifZeynepSungur/soundscape/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/aray%C3%BCz-Streamlit-FF4B4B)

**SoundScape AI**, bir ses kaydını analiz ederek kaydın **hangi tür ortamda**
alınmış olabileceğini tahmin eden, yapay zekâ destekli bir ses analiz ve
sınıflandırma sistemidir. Dosya bütünlüğü özetleri, metadata analizi ve
indirilebilir PDF raporu gibi adli bilişim özellikleriyle desteklenmiştir.

| Sınıf | Ortam |
|---|---|
| `street` | Şehir merkezi / cadde |
| `forest` | Orman / doğa |
| `office` | Ofis |
| `home` | Ev |
| `metro` | Metro istasyonu |

> **Kapsam:** Sistem kesin coğrafi konum veya adres tespiti **yapmaz**;
> yalnızca sesin ait olabileceği ortam **türünü** tahmin eder.

## Özellikler

- Ses dosyası yükleme (WAV, MP3, FLAC, OGG, M4A) veya mikrofonla doğrudan kayıt
- Tarayıcıda dinleme, dalga formu, mel spektrogram ve MFCC grafikleri
- Sınıf bazında olasılıklarla ortam tahmini
- Düşük güvenli (belirsiz) tahminlerde uyarı
- Dosya metadata'sı ve orijinal baytlar üzerinden MD5 / SHA-1 / SHA-256 özetleri
- Tek tıkla PDF analiz raporu
- Modüler ve test edilmiş kod; her push'ta otomatik testler (GitHub Actions)

## Hızlı başlangıç

```bash
git clone https://github.com/ElifZeynepSungur/soundscape.git
cd soundscape
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

streamlit run app.py               # tarayıcıda http://localhost:8501 açılır
```

Eğitilmiş model yokken uygulama **demo modunda** çalışır: ekranda açıkça
belirtilir ve skorlar gerçek tahmin değildir. Bu sayede arayüz, model
eğitimi tamamlanmadan da kullanılabilir.

### Temel modeli eğitme

Veri setini `data/raw/<sınıf>/` altına yerleştirin ([data/README.md](data/README.md)), ardından:

```bash
python scripts/train_baseline.py   # models/soundscape_model.joblib dosyasını oluşturur
```

Uygulama bir sonraki açılışta modeli kendiliğinden kullanmaya başlar.

### Testleri çalıştırma

```bash
pytest
```

## Mimari

```
dosya yükleme / mikrofon
        │
        ▼
 audio.loader ──► forensics (özetler, metadata)
        │
        ▼
 audio.preprocessing ──► audio.features (MFCC + spektral özellikler)
        │
        ▼
 models.predictor  ──►  Prediction (sınıf, skorlar, güven)
        │
        ▼
 app (Streamlit arayüzü, Plotly grafikleri, PDF raporu)
```

`src/soundscape/pipeline.py` tek entegrasyon noktasıdır: arayüz yalnızca
`analyse()` fonksiyonunu çağırır, modüllere doğrudan erişmez. Ayrıntılar:
[docs/architecture.md](docs/architecture.md).

```
soundscape/
├── app.py                     # Streamlit giriş noktası
├── src/soundscape/
│   ├── config.py              # ortak sabitler (sınıflar, örnekleme hızı, eşikler)
│   ├── pipeline.py            # uçtan uca analiz
│   ├── audio/                 # yükleme, ön işleme, özellik çıkarımı   (1. Kişi)
│   ├── forensics/             # özetler (hash), metadata               (1. Kişi)
│   ├── models/                # tahmin motoru, modeller                 (2. Kişi)
│   └── app/                   # grafikler, PDF raporu                   (3. Kişi)
├── scripts/train_baseline.py  # temel model eğitimi                     (2. Kişi)
├── tests/                     # pytest testleri
├── data/  models/  notebooks/  docs/
└── .github/                   # CI, issue ve PR şablonları
```

## Ekip

| Rol | Sorumluluk | GitHub |
|---|---|---|
| Ses İşleme ve Sistem Mimarisi | veri, ön işleme, özellik çıkarımı | @TBD |
| Yapay Zekâ ve Model Geliştirme | modeller, değerlendirme, tahmin motoru | @TBD |
| Uygulama Geliştirme ve Sistem Entegrasyonu | arayüz, görselleştirme, entegrasyon, raporlama | [@ElifZeynepSungur](https://github.com/ElifZeynepSungur) |

Ekip çalışma düzeni için [CONTRIBUTING.md](CONTRIBUTING.md) dosyasına bakın.

## Kullanılan teknolojiler

Python · NumPy · Pandas · SciPy · Librosa · scikit-learn · (PyTorch, opsiyonel CNN) ·
Plotly · Matplotlib · Streamlit · fpdf2 · hashlib · pytest · GitHub Actions

## Yol haritası

- [x] Proje yapısı, ortak ayarlar, CI
- [x] Streamlit arayüzü: dosya yükleme, mikrofon, dinleme, biçim kontrolü
- [x] Dalga formu, spektrogram, MFCC ve olasılık grafikleri
- [x] Metadata, SHA-256 bütünlük kontrolü, belirsiz tahmin uyarısı, PDF raporu
- [ ] Veri setinin seçilmesi ve hazırlanması
- [ ] Random Forest ve SVM modelleri, hiperparametre optimizasyonu
- [ ] Model karşılaştırması (accuracy, precision, recall, F1, confusion matrix)
- [ ] Opsiyonel CNN modeli
- [ ] Docker desteği ve çevrim içi demo

Yazı tipi: PDF raporlarında [DejaVu Sans](https://dejavu-fonts.github.io/) kullanılmaktadır (lisansı `src/soundscape/app/fonts/LICENSE.txt`).
