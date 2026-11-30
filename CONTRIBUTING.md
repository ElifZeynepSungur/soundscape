# Ekip Çalışma Kuralları

Bu belge üç kişinin aynı repoda çakışmadan çalışabilmesi için ortak kuralları içerir.

## İlk kurulum (herkes bir kez yapar)

```bash
git clone https://github.com/ElifZeynepSungur/soundscape.git
cd soundscape
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                             # her şey yeşil olmalı
streamlit run app.py
```

## Kim nerede çalışır

| Kişi | Klasörler |
|---|---|
| 1. Kişi — Ses İşleme ve Mimari | `src/soundscape/audio/`, `src/soundscape/forensics/`, `data/` |
| 2. Kişi — Model Geliştirme | `src/soundscape/models/`, `scripts/`, `notebooks/` |
| 3. Kişi — Uygulama ve Entegrasyon | `app.py`, `src/soundscape/app/`, `src/soundscape/pipeline.py` |

Ortak dosyalar (`config.py`, `docs/architecture.md`, `requirements.txt`) değişecekse
önce ekipte konuşulur. Modüller arasındaki arayüzler `docs/architecture.md` dosyasında
yazılıdır; bir imzayı değiştirmeden önce onu kullanan kişiye haber verin.

## Günlük iş akışı

1. **Her iş için bir Issue** açın (ya da size atanmış olanı alın).
2. `main` güncelken yeni bir branch açın:
   ```bash
   git checkout main
   git pull
   git checkout -b feature/kisa-aciklama      # ör. feature/svm-model, fix/mp3-yukleme
   ```
3. Küçük ve anlamlı commit'ler atın:
   ```bash
   git add .
   git commit -m "Add SVM model with grid search"
   git push -u origin feature/kisa-aciklama
   ```
4. GitHub'da **Pull Request** açın, açıklamada ilgili issue'yu belirtin (`Closes #12`).
5. **En az bir ekip arkadaşı** PR'ı inceler ve onaylar. Testler (GitHub Actions) yeşil olmalı.
6. Onaydan sonra `main`'e merge edin, branch'i silin.

> `main` branch'ine doğrudan push yapmayın. Her üyenin katkısı kendi hesabından
> görünmeli; bu hem değerlendirme hem de CV için önemli.

## Branch isimleri

| Önek | Ne için |
|---|---|
| `feature/` | Yeni özellik |
| `fix/` | Hata düzeltme |
| `docs/` | Dokümantasyon |
| `test/` | Test ekleme |
| `refactor/` | Davranışı değiştirmeyen kod düzenlemesi |

## Commit mesajları

Türkçe, kısa ve ne yapıldığını anlatan: `MFCC delta özellikleri eklendi`, `Boş dosya yüklemede çökme düzeltildi`.

## Kod kuralları

- Sabit değerler (`SAMPLE_RATE`, sınıf listesi, eşik) sadece `config.py` içinde.
- Yeni fonksiyon = yeni test (`tests/` altında).
- Yorumlar, belgeler ve kullanıcıya görünen tüm metinler Türkçe; değişken ve fonksiyon adları İngilizce.
- Push etmeden önce: `pytest` ve `ruff check .`
- Veri dosyaları ve eğitilmiş modeller Git'e eklenmez (`.gitignore` bunu engeller).
