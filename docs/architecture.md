# Mimari

## Modüller arası sözleşmeler

Ekibin üç parçası birkaç küçük ve sabit arayüz üzerinden buluşur. Bu
fonksiyonların imzaları değişmediği sürece herkes kendi modülünü rahatça
değiştirebilir.

| Arayüz | Sorumlu | Kullanan |
|---|---|---|
| `audio.validate_upload(filename, data) -> ext` | 1. Kişi | pipeline |
| `audio.load_audio(yol_veya_baytlar) -> (y, sr)` | 1. Kişi | pipeline, eğitim |
| `audio.preprocess(y, sr) -> y` | 1. Kişi | modeller |
| `audio.extract_feature_vector(y, sr) -> np.ndarray` (uzunluk `FEATURE_SIZE`) | 1. Kişi | modeller, eğitim |
| `models.load_predictor() -> Predictor` | 2. Kişi | uygulama |
| `Predictor.predict(y, sr) -> Prediction` | 2. Kişi | pipeline |
| `pipeline.analyse(filename, data, predictor) -> AnalysisResult` | 3. Kişi | uygulama |

### Kurallar

1. **Sabit değerler `config.py` içinde durur.** Örnekleme hızı, kayıt uzunluğu,
   sınıf listesi ve güven eşiği başka hiçbir yerde elle yazılmaz.
2. **Özellik değişikliği sürüm artırmayı gerektirir.** `extract_feature_vector`
   çıktısının uzunluğu veya sırası değişirse `FEATURE_VERSION` artırılır; böylece
   eski modeller sessizce yanlış sonuç vermek yerine yüklenmeyi reddeder.
3. **Modeller paket olarak kaydedilir:** `{"model", "classes", "feature_version", "name"}`
   joblib ile `models/soundscape_model.joblib` yoluna.
4. **Kullanıcıya gösterilecek hatalar** okunabilir bir mesajla `AudioValidationError`
   olarak fırlatılır; uygulama bu mesajı olduğu gibi gösterir.
5. **Özetler (hash) yüklenen orijinal baytlar üzerinden**, çözümleme veya yeniden
   örneklemeden önce hesaplanır.

## Yeni model ekleme (2. Kişi)

`name` özelliği ve `predict(y, sr) -> Prediction` metodu olan bir sınıf yazın
(örnek: `SklearnPredictor`) ve `load_predictor()` içinden döndürün. CNN için
tahminci `audio.compute_mel_spectrogram` fonksiyonunu kendisi çağırabilir.
Arayüzde değişiklik gerekmez.

## Tahmin akışı

1. `validate_upload` uzantıyı, boyutu ve dosyanın boş olup olmadığını kontrol eder
2. `compute_hashes` ve `extract_metadata` orijinal baytları okur
3. `load_audio` sesi `SAMPLE_RATE` hızında mono olarak çözer ve en kısa süreyi kontrol eder
4. Gösterim için mel spektrogram ve MFCC hesaplanır
5. Tahminci ön işleme yapar, özellikleri çıkarır ve sınıf olasılıklarını döndürür
6. En yüksek olasılık `CONFIDENCE_THRESHOLD` altındaysa arayüz ve rapor uyarı gösterir
