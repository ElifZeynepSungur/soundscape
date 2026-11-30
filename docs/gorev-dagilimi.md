# Görev Dağılımı ve Yol Haritası

Durum: ✅ tamamlandı · 🟡 temel sürüm var, geliştirilecek · ⬜ yapılmadı

## 1. Kişi — Ses İşleme ve Sistem Mimarisi

| Görev | Durum | Dosya |
|---|---|---|
| Proje mimarisi ve klasör yapısı | ✅ | tüm repo |
| Geliştirme ortamı, kütüphaneler | ✅ | `requirements*.txt` |
| Veri setinin bulunması ve indirilmesi | ⬜ | `data/README.md` |
| Verilerin etiketlere göre düzenlenmesi | ⬜ | `data/raw/<sınıf>/` |
| Ses yükleme ve format doğrulama | 🟡 | `audio/loader.py` |
| Ön işleme (normalizasyon, sabit uzunluk) | 🟡 | `audio/preprocessing.py` |
| MFCC ve spektral özellik çıkarımı | 🟡 | `audio/features.py` |
| Metadata ve SHA-256 bütünlük kontrolü | 🟡 | `forensics/` |

## 2. Kişi — Yapay Zekâ ve Model Geliştirme

| Görev | Durum | Dosya |
|---|---|---|
| Tahmin motoru arayüzü (`Predictor`, `Prediction`) | ✅ | `models/predictor.py` |
| Düşük güven uyarısı | ✅ | `Prediction.is_uncertain` |
| Baseline Random Forest eğitim betiği | 🟡 | `scripts/train_baseline.py` |
| Train / validation / test ayrımı | ⬜ | |
| SVM modeli | ⬜ | |
| Hiperparametre optimizasyonu | ⬜ | |
| Accuracy, Precision, Recall, F1, Confusion Matrix | ⬜ | |
| Tahmin süresi ölçümü | ✅ | `Prediction.inference_ms` |
| Yanlış sınıflandırma analizi | ⬜ | `notebooks/` |
| CNN (zaman kalırsa) | ⬜ | |

## 3. Kişi — Uygulama Geliştirme ve Sistem Entegrasyonu

| Görev | Durum | Dosya |
|---|---|---|
| Kullanıcı arayüzü | ✅ | `app.py` |
| Dosya yükleme, dinleme, format kontrolü | ✅ | `app.py` |
| Mikrofonla kayıt | ✅ | `app.py` (`st.audio_input`) |
| Analiz ve model entegrasyonu | ✅ | `pipeline.py` |
| Dalga formu, spektrogram, MFCC grafikleri | ✅ | `app/plots.py` |
| Tahmin sonuçları grafiği | ✅ | `app/plots.py` |
| Metadata ve hash gösterimi | ✅ | `app.py` |
| Belirsiz tahmin uyarısı | ✅ | `app.py` |
| PDF analiz raporu | ✅ | `app/report.py` |
| Hata yönetimi | ✅ | `app.py`, `AudioValidationError` |
| Uçtan uca testler | 🟡 | `tests/test_app.py` |
| Gerçek modelle entegrasyon testi | ⬜ | model hazır olunca |
| Docker ve çevrim içi demo | ⬜ | |
| Kullanım dokümantasyonu | 🟡 | `README.md` |

## Ortak

- Teknik kararlar ekipçe alınır, her üye kendi hesabından katkı yapar
- PR'lar karşılıklı incelenir (bkz. `CONTRIBUTING.md`)
- Proje raporu, sunum ve demo; her üye kendi bölümünü sunar
