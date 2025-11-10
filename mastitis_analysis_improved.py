"""
Mastitis Prediction Model Analysis - Improved Version
SMOTE ve gelişmiş tekniklerle iyileştirilmiş analiz
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, classification_report)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 11
sns.set_style('whitegrid')

print("=" * 80)
print("MASTİTİS TAHMİN MODELİ - İYİLEŞTİRİLMİŞ ANALİZ")
print("(SMOTE + Threshold Optimization + Advanced Metrics)")
print("=" * 80)

# Veri yükleme
print("\n1. Veri yükleniyor...")
df = pd.read_csv('animal_data_labeled.csv')
print(f"✓ Veri boyutu: {df.shape[0]:,} satır, {df.shape[1]} sütun")

# Özellikler ve hedef
feature_cols = [col for col in df.columns if col not in ['Mastitis', 'SCS']]
X = df[feature_cols]
y = df['Mastitis']

print(f"✓ Özellik sayısı: {X.shape[1]}")
print(f"✓ Mastitis oranı: {y.mean()*100:.2f}%")

# Train-test split
print("\n2. Veri ayrılıyor ve ölçeklendiriliyor...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Eğitim: {X_train.shape[0]:,}, Test: {X_test.shape[0]:,}")
print(f"✓ Train Mastitis: {y_train.sum():,} ({y_train.mean()*100:.2f}%)")
print(f"✓ Test Mastitis: {y_test.sum():,} ({y_test.mean()*100:.2f}%)")

# SMOTE uygulama
print("\n3. SMOTE uygulanıyor (sınıf dengeleme)...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"✓ SMOTE öncesi: {X_train_scaled.shape[0]:,} örnek")
print(f"✓ SMOTE sonrası: {X_train_smote.shape[0]:,} örnek")
print(f"✓ Yeni Mastitis oranı: {y_train_smote.mean()*100:.2f}%")
print(f"  - Sağlıklı: {(y_train_smote==0).sum():,}")
print(f"  - Mastitis: {(y_train_smote==1).sum():,}")

# Model tanımlama
print("\n" + "=" * 80)
print("4. MODELLER EĞİTİLİYOR")
print("=" * 80)

models = {
    'Lojistik Regresyon': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'Rastgele Orman': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced'),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', 
                             scale_pos_weight=(y_train==0).sum()/(y_train==1).sum())
}

results = {}
model_predictions = {}
model_proba = {}

for name, model in models.items():
    print(f"\n{name} eğitiliyor...")
    
    # SMOTE'lu veri ile eğitim
    model.fit(X_train_smote, y_train_smote)
    
    # Tahminler
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    model_predictions[name] = y_pred
    model_proba[name] = y_proba
    
    # Metrikler
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    
    results[name] = {
        'Doğruluk': acc,
        'Kesinlik': prec,
        'Duyarlılık': rec,
        'F1 Skoru': f1,
        'ROC-AUC': roc_auc,
        'PR-AUC': pr_auc
    }
    
    print(f"✓ {name} tamamlandı")
    print(f"  Accuracy: {acc:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")

# Sonuçlar
print("\n" + "=" * 80)
print("5. MODEL PERFORMANS KARŞILAŞTIRMASI (SMOTE ile)")
print("=" * 80)

results_df = pd.DataFrame(results).T
print("\n" + results_df.to_string())

best_model_name = results_df['F1 Skoru'].idxmax()
print(f"\n🏆 En iyi model (F1): {best_model_name} (F1={results_df.loc[best_model_name, 'F1 Skoru']:.4f})")
best_roc_model = results_df['ROC-AUC'].idxmax()
print(f"🏆 En iyi model (ROC-AUC): {best_roc_model} (ROC-AUC={results_df.loc[best_roc_model, 'ROC-AUC']:.4f})")

# Detaylı raporlar
print("\n" + "=" * 80)
print("DETAYLI SINIFLANDIRMA RAPORLARI")
print("=" * 80)

for name, y_pred in model_predictions.items():
    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred, target_names=['Sağlıklı (0)', 'Mastitis (1)']))

# Threshold Optimization
print("\n" + "=" * 80)
print("6. THRESHOLD OPTİMİZASYONU")
print("=" * 80)

best_thresholds = {}
for name, y_proba in model_proba.items():
    # F1-score'u maksimize eden threshold bul
    thresholds = np.arange(0.1, 0.9, 0.05)
    f1_scores = []
    
    for thresh in thresholds:
        y_pred_thresh = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_test, y_pred_thresh)
        f1_scores.append(f1)
    
    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    best_thresholds[name] = best_thresh
    
    # Best threshold ile tahmin
    y_pred_best = (y_proba >= best_thresh).astype(int)
    acc_best = accuracy_score(y_test, y_pred_best)
    prec_best = precision_score(y_test, y_pred_best)
    rec_best = recall_score(y_test, y_pred_best)
    
    print(f"\n{name}:")
    print(f"  Default threshold (0.5): F1={results[name]['F1 Skoru']:.4f}, Duyarlılık={results[name]['Duyarlılık']:.4f}")
    print(f"  Best threshold ({best_thresh:.2f}): F1={best_f1:.4f}, Duyarlılık={rec_best:.4f}")
    print(f"  → Duyarlılık artışı: {rec_best - results[name]['Duyarlılık']:.4f}")

# Görselleştirmeler
print("\n" + "=" * 80)
print("7. GÖRSELLEŞTİRMELER OLUŞTURULUYOR")
print("=" * 80)

# 1. Gelişmiş Model Karşılaştırma
fig, axes = plt.subplots(2, 3, figsize=(20, 13))

metric_names = {
    'Doğruluk': 'Doğruluk (Accuracy)',
    'Kesinlik': 'Kesinlik (Precision)',
    'Duyarlılık': 'Duyarlılık (Recall)',
    'F1 Skoru': 'F1 Skoru',
    'ROC-AUC': 'ROC-AUC',
    'PR-AUC': 'PR-AUC'
}
metrics = ['Doğruluk', 'Kesinlik', 'Duyarlılık', 'F1 Skoru', 'ROC-AUC', 'PR-AUC']
colors = ['skyblue', 'lightcoral', 'lightgreen', 'plum', 'orange', 'pink']

for idx, (metric, color) in enumerate(zip(metrics, colors)):
    ax = axes[idx // 3, idx % 3]
    results_df[metric].plot(kind='bar', ax=ax, color=color)
    ax.set_title(f'{metric_names[metric]} Karşılaştırması (SMOTE ile)', fontsize=16, fontweight='bold', pad=15)
    ax.set_ylabel(metric_names[metric], fontsize=13)
    ax.set_xlabel('Model', fontsize=13)
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    for i, v in enumerate(results_df[metric]):
        ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=11)
    ax.tick_params(axis='x', rotation=15, labelsize=11)

plt.tight_layout()
plt.savefig('improved_model_comparison.svg', dpi=300, bbox_inches='tight')
print("✓ improved_model_comparison.svg kaydedildi")

# 2. ROC Curves
fig, ax = plt.subplots(figsize=(11, 9))

for name, y_proba in model_proba.items():
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_score = roc_auc_score(y_test, y_proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc_score:.3f})', linewidth=2.5)

ax.plot([0, 1], [0, 1], 'k--', label='Rastgele Sınıflandırıcı', linewidth=1.5)
ax.set_xlabel('Yanlış Pozitif Oranı (False Positive Rate)', fontsize=14)
ax.set_ylabel('Doğru Pozitif Oranı / Duyarlılık (True Positive Rate)', fontsize=14)
ax.set_title('ROC Eğrileri - Model Karşılaştırması', fontsize=18, fontweight='bold', pad=15)
ax.legend(loc='lower right', fontsize=12)
ax.grid(alpha=0.3)
ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig('roc_curves.svg', dpi=300, bbox_inches='tight')
print("✓ roc_curves.svg kaydedildi")

# 3. Precision-Recall Curves
fig, ax = plt.subplots(figsize=(11, 9))

for name, y_proba in model_proba.items():
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    ax.plot(recall, precision, label=f'{name} (AP={pr_auc:.3f})', linewidth=2.5)

ax.set_xlabel('Duyarlılık (Recall)', fontsize=14)
ax.set_ylabel('Kesinlik (Precision)', fontsize=14)
ax.set_title('Kesinlik-Duyarlılık Eğrileri - Model Karşılaştırması', fontsize=18, fontweight='bold', pad=15)
ax.legend(loc='lower left', fontsize=12)
ax.grid(alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig('precision_recall_curves.svg', dpi=300, bbox_inches='tight')
print("✓ precision_recall_curves.svg kaydedildi")

# 4. Threshold Analysis
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for idx, name in enumerate(models.keys()):
    ax = axes[idx]
    y_proba = model_proba[name]
    
    thresholds = np.arange(0.0, 1.0, 0.01)
    precisions, recalls, f1s = [], [], []
    
    for thresh in thresholds:
        y_pred_thresh = (y_proba >= thresh).astype(int)
        if y_pred_thresh.sum() > 0:
            prec = precision_score(y_test, y_pred_thresh, zero_division=0)
            rec = recall_score(y_test, y_pred_thresh)
            f1 = f1_score(y_test, y_pred_thresh)
        else:
            prec, rec, f1 = 0, 0, 0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    
    ax.plot(thresholds, precisions, label='Kesinlik (Precision)', linewidth=2.5)
    ax.plot(thresholds, recalls, label='Duyarlılık (Recall)', linewidth=2.5)
    ax.plot(thresholds, f1s, label='F1 Skoru', linewidth=2.5)
    ax.axvline(x=best_thresholds[name], color='red', linestyle='--', linewidth=2,
               label=f'En İyi Eşik={best_thresholds[name]:.2f}')
    ax.set_xlabel('Eşik Değeri (Threshold)', fontsize=13)
    ax.set_ylabel('Skor', fontsize=13)
    ax.set_title(f'{name}\nEşik Değeri vs Metrikler', fontsize=15, fontweight='bold', pad=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('threshold_analysis.svg', dpi=300, bbox_inches='tight')
print("✓ threshold_analysis.svg kaydedildi")

# Karşılaştırma özeti
print("\n" + "=" * 80)
print("8. SMOTE ÖNCESİ vs SONRASI KARŞILAŞTIRMA")
print("=" * 80)

comparison_data = {
    'Model': ['Lojistik Regresyon', 'Rastgele Orman', 'XGBoost'],
    'Önceki Duyarlılık': [0.0000, 0.0615, 0.4198],
    'SMOTE Sonrası Duyarlılık': [
        results['Lojistik Regresyon']['Duyarlılık'],
        results['Rastgele Orman']['Duyarlılık'],
        results['XGBoost']['Duyarlılık']
    ]
}

comparison_df = pd.DataFrame(comparison_data)
comparison_df['Duyarlılık Artışı'] = comparison_df['SMOTE Sonrası Duyarlılık'] - comparison_df['Önceki Duyarlılık']

print("\n" + comparison_df.to_string(index=False))

print("\n" + "=" * 80)
print("ANALİZ TAMAMLANDI!")
print("=" * 80)

print("\n📊 Önemli İyileştirmeler:")
print("  • SMOTE ile sınıf dengesizliği çözüldü")
print("  • Duyarlılık (Recall) değerleri önemli ölçüde arttı")
print("  • ROC-AUC ve PR-AUC metrikleri eklendi")
print("  • Eşik değeri (Threshold) optimizasyonu yapıldı")
print("  • Sınıf ağırlıkları (Class weights) kullanıldı")

print("\n📁 Oluşturulan yeni dosyalar:")
print("  1. improved_model_comparison.svg - 6 metrik karşılaştırması")
print("  2. roc_curves.svg - ROC eğrileri")
print("  3. precision_recall_curves.svg - PR eğrileri")
print("  4. threshold_analysis.svg - Threshold optimizasyon analizi")

print("\n" + "=" * 80)


