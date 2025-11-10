"""
Mastitis Prediction Model Analysis
Süt üretimiyle ilgili veriler kullanılarak mastitis hastalığının tahmini
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Ayarlar
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 11
sns.set_style('whitegrid')

print("=" * 80)
print("MASTİTİS TAHMİN MODELİ ANALİZİ")
print("=" * 80)

# 1. CSV dosyasını oku
print("\n1. Veri yükleniyor...")
df = pd.read_csv('animal_data_labeled.csv')
print(f"✓ Veri boyutu: {df.shape[0]:,} satır, {df.shape[1]} sütun")

# İlk birkaç satırı göster
print("\nİlk 5 satır:")
print(df.head())

print("\nSütun isimleri:")
print(df.columns.tolist())

print("\nVeri tipleri:")
print(df.dtypes)

print("\nEksik değer analizi:")
print(df.isnull().sum())

# Mastitis dağılımı
print("\nMastitis sınıf dağılımı:")
print(df['Mastitis'].value_counts())
print(f"Mastitis oranı: {df['Mastitis'].mean()*100:.2f}%")

# 2-3. Girdiler (X) ve Hedef (y) ayırma
print("\n2-3. Özellikler ve hedef değişken ayrılıyor...")

# SCS sütununu çıkar, Mastitis'i hedef olarak kullan
feature_cols = [col for col in df.columns if col not in ['Mastitis', 'SCS']]
X = df[feature_cols]
y = df['Mastitis']

print(f"✓ Özellik sayısı: {X.shape[1]}")
print(f"✓ Kullanılan özellikler: {feature_cols}")

# 4. Veriyi eğitim ve test setine ayır
print("\n4. Veri eğitim/test setine ayrılıyor (%80/%20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✓ Eğitim seti: {X_train.shape[0]:,} örnek")
print(f"✓ Test seti: {X_test.shape[0]:,} örnek")

# Verileri ölçeklendir
print("\nVeriler ölçeklendiriliyor (StandardScaler)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Ölçeklendirme tamamlandı")

# 5. Modelleri kur ve eğit
print("\n" + "=" * 80)
print("5. MODELLER EĞİTİLİYOR")
print("=" * 80)

models = {
    'Lojistik Regresyon': LogisticRegression(max_iter=1000, random_state=42),
    'Rastgele Orman': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
}

results = {}

for name, model in models.items():
    print(f"\n{name} eğitiliyor...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    # Metrikleri hesapla
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results[name] = {
        'Doğruluk': acc,
        'Kesinlik': prec,
        'Duyarlılık': rec,
        'F1 Skoru': f1
    }
    
    print(f"✓ {name} eğitimi tamamlandı")
    print(f"  Accuracy: {acc:.4f}")

# 6-7. Sonuçları tablo halinde göster
print("\n" + "=" * 80)
print("6-7. MODEL PERFORMANS KARŞILAŞTIRMASI")
print("=" * 80)

results_df = pd.DataFrame(results).T
print("\n" + results_df.to_string())

# En iyi model
best_model_name = results_df['F1 Skoru'].idxmax()
print(f"\n🏆 En iyi model: {best_model_name} (F1 Skoru: {results_df.loc[best_model_name, 'F1 Skoru']:.4f})")

# Detaylı raporlar
print("\n" + "=" * 80)
print("DETAYLI SINIFLANDIRMA RAPORLARI")
print("=" * 80)

for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred, target_names=['Sağlıklı (0)', 'Mastitis (1)']))

# 8. EC değerlerinin Mastitis ile korelasyonunu görselleştir
print("\n" + "=" * 80)
print("8. GÖRSELLEŞTİRMELER OLUŞTURULUYOR")
print("=" * 80)

# EC sütunlarını bul
ec_cols = [col for col in df.columns if col.startswith('EC')]
print(f"\nEC sütunları: {ec_cols}")

# Görselleştirme 1: Model Performans Karşılaştırması
fig, axes = plt.subplots(2, 2, figsize=(16, 13))

# Doğruluk karşılaştırması
ax = axes[0, 0]
results_df['Doğruluk'].plot(kind='bar', ax=ax, color='skyblue')
ax.set_title('Model Doğruluk Karşılaştırması', fontsize=18, fontweight='bold', pad=15)
ax.set_ylabel('Doğruluk (Accuracy)', fontsize=14)
ax.set_xlabel('Model', fontsize=14)
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)
for i, v in enumerate(results_df['Doğruluk']):
    ax.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontsize=11)
ax.tick_params(axis='x', rotation=15, labelsize=12)

# Kesinlik karşılaştırması
ax = axes[0, 1]
results_df['Kesinlik'].plot(kind='bar', ax=ax, color='lightcoral')
ax.set_title('Model Kesinlik Karşılaştırması', fontsize=18, fontweight='bold', pad=15)
ax.set_ylabel('Kesinlik (Precision)', fontsize=14)
ax.set_xlabel('Model', fontsize=14)
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)
for i, v in enumerate(results_df['Kesinlik']):
    ax.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontsize=11)
ax.tick_params(axis='x', rotation=15, labelsize=12)

# Duyarlılık karşılaştırması
ax = axes[1, 0]
results_df['Duyarlılık'].plot(kind='bar', ax=ax, color='lightgreen')
ax.set_title('Model Duyarlılık Karşılaştırması', fontsize=18, fontweight='bold', pad=15)
ax.set_ylabel('Duyarlılık (Recall)', fontsize=14)
ax.set_xlabel('Model', fontsize=14)
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)
for i, v in enumerate(results_df['Duyarlılık']):
    ax.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontsize=11)
ax.tick_params(axis='x', rotation=15, labelsize=12)

# F1 Skoru karşılaştırması
ax = axes[1, 1]
results_df['F1 Skoru'].plot(kind='bar', ax=ax, color='plum')
ax.set_title('Model F1 Skoru Karşılaştırması', fontsize=18, fontweight='bold', pad=15)
ax.set_ylabel('F1 Skoru', fontsize=14)
ax.set_xlabel('Model', fontsize=14)
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)
for i, v in enumerate(results_df['F1 Skoru']):
    ax.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontsize=11)
ax.tick_params(axis='x', rotation=15, labelsize=12)

plt.tight_layout()
plt.savefig('model_comparison.svg', dpi=300, bbox_inches='tight')
print("✓ Model karşılaştırma grafiği kaydedildi: model_comparison.svg")

# Görselleştirme 2: EC değerleri ile Mastitis korelasyonu (Heatmap)
if len(ec_cols) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Korelasyon matrisi
    ax = axes[0]
    correlation_data = df[ec_cols + ['Mastitis']].corr()
    sns.heatmap(correlation_data, annot=True, cmap='coolwarm', center=0, 
                fmt='.3f', ax=ax, cbar_kws={'label': 'Korelasyon'}, annot_kws={'size': 10})
    ax.set_title('EC Değerleri ve Mastitis Korelasyon Matrisi', fontsize=16, fontweight='bold', pad=15)
    ax.tick_params(labelsize=11)
    
    # EC değerlerinin Mastitis ile korelasyonu (bar plot)
    ax = axes[1]
    ec_mastitis_corr = df[ec_cols].corrwith(df['Mastitis']).sort_values(ascending=False)
    ec_mastitis_corr.plot(kind='bar', ax=ax, color='steelblue')
    ax.set_title('EC Değerlerinin Mastitis ile Korelasyonu', fontsize=16, fontweight='bold', pad=15)
    ax.set_ylabel('Korelasyon Katsayısı', fontsize=14)
    ax.set_xlabel('EC Sütunları', fontsize=14)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)
    ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    plt.savefig('ec_mastitis_correlation.svg', dpi=300, bbox_inches='tight')
    print("✓ EC-Mastitis korelasyon grafiği kaydedildi: ec_mastitis_correlation.svg")

# Görselleştirme 3: EC değerleri scatter plot (ilk 2 EC değeri)
if len(ec_cols) >= 2:
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Sampling yaparak daha hızlı görselleştirme
    sample_size = min(10000, len(df))
    df_sample = df.sample(n=sample_size, random_state=42)
    
    colors = ['green' if x == 0 else 'red' for x in df_sample['Mastitis']]
    ax.scatter(df_sample[ec_cols[0]], df_sample[ec_cols[1]], 
               c=colors, alpha=0.3, s=10)
    ax.set_xlabel(ec_cols[0], fontsize=14)
    ax.set_ylabel(ec_cols[1], fontsize=14)
    ax.set_title(f'{ec_cols[0]} vs {ec_cols[1]} (Mastitis ile)\nYeşil: Sağlıklı, Kırmızı: Mastitis', 
                 fontsize=16, fontweight='bold', pad=15)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=12)
    
    plt.tight_layout()
    plt.savefig('ec_scatter_plot.svg', dpi=300, bbox_inches='tight')
    print("✓ EC scatter plot kaydedildi: ec_scatter_plot.svg")

# Feature importance (Random Forest için)
print("\n" + "=" * 80)
print("ÖZELLIK ÖNEMLİLİĞİ (RANDOM FOREST)")
print("=" * 80)

rf_model = models['Rastgele Orman']
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nİlk 10 en önemli özellik:")
print(feature_importance.head(10).to_string(index=False))

# Feature importance görselleştirme
fig, ax = plt.subplots(figsize=(12, 8))
top_features = feature_importance.head(15)
ax.barh(range(len(top_features)), top_features['Importance'], color='teal')
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'])
ax.set_xlabel('Önem Skoru', fontsize=14)
ax.set_title('En Önemli 15 Özellik (Rastgele Orman)', fontsize=16, fontweight='bold', pad=15)
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('feature_importance.svg', dpi=300, bbox_inches='tight')
print("✓ Özellik önemi grafiği kaydedildi: feature_importance.svg")

# Confusion Matrix görselleştirme
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (name, model) in enumerate(models.items()):
    y_pred = model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred)
    
    ax = axes[idx]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                xticklabels=['Sağlıklı', 'Mastitis'],
                yticklabels=['Sağlıklı', 'Mastitis'], annot_kws={'size': 12})
    ax.set_title(f'{name}\nKarışıklık Matrisi', fontsize=14, fontweight='bold', pad=10)
    ax.set_ylabel('Gerçek Değer', fontsize=12)
    ax.set_xlabel('Tahmin', fontsize=12)
    ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('confusion_matrices.svg', dpi=300, bbox_inches='tight')
print("✓ Confusion matrix grafiği kaydedildi: confusion_matrices.svg")

print("\n" + "=" * 80)
print("ANALİZ TAMAMLANDI!")
print("=" * 80)
print("\nOluşturulan dosyalar:")
print("  1. model_comparison.svg - Model performans karşılaştırması")
print("  2. ec_mastitis_correlation.svg - EC değerleri korelasyon analizi")
print("  3. ec_scatter_plot.svg - EC değerleri scatter plot")
print("  4. feature_importance.svg - Özellik önem sıralaması")
print("  5. confusion_matrices.svg - Confusion matrix'ler")
print("\n" + "=" * 80)

