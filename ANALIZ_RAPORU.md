# MASTİTİS TAHMİN MODELİ - ANALİZ RAPORU

## 📊 Veri Özeti

- **Toplam Veri:** 1,048,575 satır, 35 sütun
- **Mastitis Oranı:** %0.22 (2,273 pozitif vaka)
- **Veri Bölünmesi:** %80 eğitim (838,860), %20 test (209,715)
- **Eksik Değer:** Yok

## 🎯 Kullanılan Özellikler

**Toplam 33 özellik kullanıldı (SCS hariç):**
- **EC (Elektriksel İletkenlik):** EC1, EC2, EC3, EC_Ave, EC5, EC6, EC7, EC8
- **MY (Süt Verimi):** MY1, MY2, MY3, MY4
- **MS (Sağım Hızı):** MS1, MS2, MS3, MS4
- **AQ (Aktivite):** AQ1, AQ2
- **Diğer:** ID, Year, Month, Day, Lactation, Milking, Parity, Cov1-Cov8

## 🤖 Model Performansları

### Performans Karşılaştırma Tablosu

| Model                | Accuracy | Precision | Recall   | F1-Score |
|---------------------|----------|-----------|----------|----------|
| Logistic Regression | 0.9978   | 0.0000    | 0.0000   | 0.0000   |
| Random Forest       | 0.9980   | 0.9655    | 0.0615   | 0.1157   |
| **XGBoost**         | **0.9987** | **0.9272** | **0.4198** | **0.5779** |

### 🏆 En İyi Model: XGBoost

**XGBoost Detaylı Sonuçlar:**
- **Accuracy:** 99.87%
- **Precision:** 92.72% - Model mastitis olarak tahmin ettiğinde %92.7 doğru
- **Recall:** 41.98% - Gerçek mastitis vakalarının %42'sini tespit ediyor
- **F1-Score:** 57.79% - Precision ve Recall'un harmonik ortalaması

## 📈 Model Analizi

### Güçlü Yönler:
1. ✅ **Yüksek Accuracy:** Tüm modeller %99+ doğruluk oranına sahip
2. ✅ **Yüksek Precision (XGBoost):** Yanlış pozitif oranı düşük
3. ✅ **Dengeli Veri Seti:** Eksik değer yok, temiz veri

### Zayıf Yönler:
1. ⚠️ **Düşük Recall:** Mastitis vakalarının sadece %42'si tespit ediliyor
2. ⚠️ **Dengesiz Veri:** Mastitis oranı sadece %0.22 (ciddi dengesizlik)
3. ⚠️ **Logistic Regression Başarısız:** Hiç pozitif vaka tahmin edemedi

### Neden Recall Düşük?
- **Sınıf Dengesizliği:** 1,046,302 sağlıklı vs 2,273 mastitis vakası (~460:1)
- Modeller çoğunluk sınıfına (sağlıklı) yönelmeye eğilimli
- Bu durum medikal/veteriner uygulamalarda kritik çünkü hastalığı kaçırmak maliyetli

## 🔬 Önemli Bulgular

### En Önemli 10 Özellik (Random Forest):

1. **ID** (0.1203) - En önemli özellik
2. **AQ2** (0.0404) - Aktivite ölçümü
3. **EC2** (0.0398) - Elektriksel iletkenlik
4. **AQ1** (0.0392) - Aktivite ölçümü
5. **EC6** (0.0388) - Elektriksel iletkenlik
6. **MS2** (0.0386) - Sağım hızı
7. **MS4** (0.0385) - Sağım hızı
8. **MS3** (0.0376) - Sağım hızı
9. **EC1** (0.0372) - Elektriksel iletkenlik
10. **MY4** (0.0361) - Süt verimi

### EC Değerleri ve Mastitis Korelasyonu:
- EC değerleri (elektriksel iletkenlik) mastitis tespitinde önemli rol oynuyor
- EC1, EC2, EC6 en önemli EC özellikleri arasında
- Korelasyon matrisi ve scatter plot'lar ilişkiyi görselleştiriyor

## 💡 Öneriler

### 1. Sınıf Dengesizliğini Çözme:
- **SMOTE (Synthetic Minority Over-sampling)** uygulayın
- **Class weights** kullanın (XGBoost: scale_pos_weight parametresi)
- **Undersampling** veya hybrid yaklaşımlar deneyin
- **Focal Loss** gibi özel loss fonksiyonları kullanın

### 2. Model İyileştirme:
- **Hiperparametre optimizasyonu** (GridSearchCV, RandomizedSearchCV)
- **Ensemble yöntemleri** (voting, stacking)
- **Threshold ayarlama** - Recall'u artırmak için decision threshold'u düşürün
- **Cross-validation** ile daha güvenilir değerlendirme

### 3. Özellik Mühendisliği:
- EC değerleri arasında **interaksiyon terimleri** oluşturun
- **Temporal features** - Zaman serisi özellikleri ekleyin
- **Polynomial features** deneyin
- ID özelliğinin neden bu kadar önemli olduğunu araştırın (data leakage?)

### 4. Alternatif Metrikler:
- **ROC-AUC** skorunu hesaplayın
- **PR-AUC** (Precision-Recall AUC) - dengesiz veri için daha uygun
- **Cost-sensitive evaluation** - FN'nin maliyetini FP'den yüksek tutun

## 📁 Oluşturulan Dosyalar

1. **model_comparison.png** - Model performans karşılaştırması (4 metrik)
2. **ec_mastitis_correlation.png** - EC değerleri korelasyon analizi (heatmap + bar plot)
3. **ec_scatter_plot.png** - EC1 vs EC2 scatter plot (mastitis ile renklendirme)
4. **feature_importance.png** - En önemli 15 özellik (Random Forest)
5. **confusion_matrices.png** - Her model için confusion matrix

## 🔍 Sonraki Adımlar

1. ✅ Sınıf dengesizliği problemini çöz (SMOTE)
2. ✅ Threshold optimizasyonu yap (recall artışı için)
3. ✅ Hiperparametre tuning uygula
4. ✅ ROC-AUC ve PR-AUC hesapla
5. ✅ Cross-validation ile modeli doğrula
6. ✅ ID özelliğini analiz et (data leakage kontrolü)
7. ✅ Temporal features ekle
8. ✅ Cost-sensitive learning uygula

## 📞 Notlar

- Bu analiz temel bir başlangıç noktasıdır
- Medikal/veteriner uygulamalarda **recall çok kritiktir** (hastalığı kaçırmamak)
- XGBoost şu an için en iyi performansı gösteriyor
- Daha fazla iyileştirme için yukarıdaki önerileri uygulayın

---
*Script: mastitis_analysis.py*

