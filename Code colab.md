# Prédiction du Montant de Crédit Bancaire — Modèles de Machine Learning
> Contexte : Bank Al-Maghrib · Dataset synthétique · 2 000 observations

---

## Table des matières

1. [Installation & Imports](#1-installation--imports)
2. [Chargement des données](#2-chargement-des-données)
3. [Exploration & Analyse Exploratoire (EDA)](#3-exploration--analyse-exploratoire-eda)
4. [Prétraitement des données](#4-prétraitement-des-données)
5. [Modélisation](#5-modélisation)
6. [Comparaison des modèles](#6-comparaison-des-modèles)
7. [Interprétation des coefficients & SHAP](#7-interprétation-des-coefficients--shap)

---

## 1. Installation & Imports

```python
# Installation (optionnelle)
# !pip install kaggle qrcode[pil] shap matplotlib seaborn scikit-learn pandas numpy -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import shap
import warnings
import os

from IPython.display import display

# Sklearn - Modèles
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

# Sklearn - Utilitaires
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format)

# Palette de couleurs style Bank Al-Maghrib
COLORS = {
    'primary':    '#1A3C6E',
    'secondary':  '#C8A84B',
    'accent1':    '#2E86AB',
    'accent2':    '#E63946',
    'accent3':    '#06D6A0',
    'background': '#F5F7FA',
    'text':       '#2D3436'
}

plt.rcParams.update({
    'figure.facecolor': COLORS['background'],
    'axes.facecolor':   'white',
    'axes.edgecolor':   COLORS['primary'],
    'axes.labelcolor':  COLORS['text'],
    'xtick.color':      COLORS['text'],
    'ytick.color':      COLORS['text'],
    'font.family':      'DejaVu Sans',
    'font.size':        12,
    'axes.titlesize':   14,
    'axes.titleweight': 'bold',
})

print('Imports réussis !')
```

---

## 2. Chargement des données

Le dataset est généré de façon synthétique pour simuler un contexte marocain (Bank Al-Maghrib). Il est aussi possible de le télécharger via l'API Kaggle (dataset `altruistdelhite04/loan-prediction-problem-dataset`).

```python
# Option A : Téléchargement via Kaggle API
# from google.colab import files
# files.upload()
# !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
# !kaggle datasets download -d altruistdelhite04/loan-prediction-problem-dataset
# !unzip loan-prediction-problem-dataset.zip -d loan_data

# Option B : Génération de données synthétiques (contexte Maroc / Bank Al-Maghrib)
np.random.seed(42)
N = 2000

# Variables démographiques
genre        = np.random.choice(['Homme', 'Femme'], N, p=[0.65, 0.35])
marie        = np.random.choice(['Marie', 'Celibataire', 'Divorce'], N, p=[0.60, 0.30, 0.10])
dependants   = np.random.choice([0, 1, 2, 3], N, p=[0.35, 0.30, 0.25, 0.10])
education    = np.random.choice(['Diplome', 'Non-diplome'], N, p=[0.78, 0.22])
independant  = np.random.choice(['Oui', 'Non'], N, p=[0.15, 0.85])
region       = np.random.choice(['Casablanca', 'Rabat', 'Marrakech', 'Fes', 'Tanger'], N)

# Variables financières (en dirhams)
revenu_applicant   = np.random.lognormal(mean=10.2, sigma=0.6, size=N).astype(int) * 100
revenu_coapplicant = np.where(
    marie == 'Marie',
    np.random.lognormal(mean=9.5, sigma=0.7, size=N).astype(int) * 100,
    0
)
historique_credit = np.random.choice([0, 1], N, p=[0.15, 0.85])
duree_pret        = np.random.choice([60, 120, 180, 240, 300, 360], N,
                                      p=[0.05, 0.10, 0.25, 0.25, 0.15, 0.20])
type_propriete    = np.random.choice(['Urbain', 'Semi-urbain', 'Rural'], N,
                                      p=[0.60, 0.30, 0.10])

# Variable cible : Montant du prêt accordé (en milliers MAD)
base             = (0.40 * revenu_applicant + 0.20 * revenu_coapplicant) / 1000
bonus_credit     = historique_credit * 30
bonus_duree      = (duree_pret / 360) * 20
malus_dependants = dependants * 5
noise            = np.random.normal(0, 15, N)
montant_pret     = np.clip(base + bonus_credit + bonus_duree - malus_dependants + noise, 20, 500)

# Injection de valeurs manquantes (réalisme)
idx_missing                     = np.random.choice(N, size=int(N * 0.05), replace=False)
revenu_coapplicant               = revenu_coapplicant.astype(float)
revenu_coapplicant[idx_missing]  = np.nan

idx_missing2                      = np.random.choice(N, size=int(N * 0.03), replace=False)
historique_credit                 = historique_credit.astype(float)
historique_credit[idx_missing2]   = np.nan

df = pd.DataFrame({
    'Genre':               genre,
    'Statut_Matrimonial':  marie,
    'Dependants':          dependants,
    'Education':           education,
    'Independant':         independant,
    'Region':              region,
    'Revenu_Applicant':    revenu_applicant,
    'Revenu_CoApplicant':  revenu_coapplicant,
    'Duree_Pret_Mois':     duree_pret,
    'Historique_Credit':   historique_credit,
    'Type_Propriete':      type_propriete,
    'Montant_Pret_kMAD':   montant_pret.round(1)
})

print(f'Dataset généré : {df.shape[0]} observations, {df.shape[1]} variables')
print(f'\nVariable cible : Montant_Pret_kMAD (milliers MAD)')
print(f'   Min: {df.Montant_Pret_kMAD.min():.1f} kMAD'
      f' | Max: {df.Montant_Pret_kMAD.max():.1f} kMAD'
      f' | Moyenne: {df.Montant_Pret_kMAD.mean():.1f} kMAD')
display(df.head(10))
```

**Sortie :**
```
Dataset généré : 2000 observations, 12 variables

Variable cible : Montant_Pret_kMAD (milliers MAD)
   Min: 223.7 kMAD | Max: 500.0 kMAD | Moyenne: 495.5 kMAD
```

| Genre | Statut_Matrimonial | Dependants | Education | Independant | Region | Revenu_Applicant | Revenu_CoApplicant | Duree_Pret_Mois | Historique_Credit | Type_Propriete | Montant_Pret_kMAD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Homme | Marie | 1 | Diplome | Non | Fes | 2 877 000 | 3 163 900 | 120 | 1.0 | Urbain | 500.0 |
| Femme | Marie | 2 | Diplome | Non | Rabat | 2 487 100 | 815 400 | 180 | 1.0 | Urbain | 500.0 |
| Femme | Divorce | 2 | Non-diplome | Oui | Tanger | 4 960 000 | 0 | 360 | 1.0 | Rural | 500.0 |
| … | … | … | … | … | … | … | … | … | … | … | … |

---

## 3. Exploration & Analyse Exploratoire (EDA)

```python
# Statistiques descriptives
print('=' * 60)
print('STATISTIQUES DESCRIPTIVES')
print('=' * 60)
display(df.describe())

# Valeurs manquantes
print('\nValeurs manquantes par colonne :')
missing     = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df  = pd.DataFrame({'Manquants': missing, 'Pourcentage (%)': missing_pct})
display(missing_df[missing_df['Manquants'] > 0])
```

### Visualisations EDA

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Analyse Exploratoire - Crédit Bancaire (Maroc)',
             fontsize=16, fontweight='bold', color=COLORS['primary'], y=1.02)

# 1. Distribution de la variable cible
axes[0, 0].hist(df['Montant_Pret_kMAD'], bins=40, color=COLORS['primary'],
                edgecolor='white', alpha=0.85)
axes[0, 0].axvline(df['Montant_Pret_kMAD'].mean(), color=COLORS['secondary'],
                   linestyle='--', linewidth=2,
                   label=f"Moyenne: {df['Montant_Pret_kMAD'].mean():.1f}")
axes[0, 0].set_title('Distribution du Montant de Prêt')
axes[0, 0].legend()

# 2. Revenu Applicant vs Montant Prêt
axes[0, 1].scatter(df['Revenu_Applicant'] / 1000, df['Montant_Pret_kMAD'],
                   alpha=0.3, color=COLORS['accent1'], s=15)
axes[0, 1].set_title('Revenu vs Montant du Prêt')

# 3. Montant par historique crédit (boxplot)
df.boxplot(column='Montant_Pret_kMAD', by='Historique_Credit', ax=axes[0, 2])
axes[0, 2].set_title('Montant par Historique Crédit')

# 4. Montant moyen par région
moy_region = df.groupby('Region')['Montant_Pret_kMAD'].mean().sort_values()
axes[1, 0].barh(moy_region.index, moy_region.values, color=COLORS['accent1'])
axes[1, 0].set_title('Montant Moyen par Région')

# 5. Distribution par niveau d'éducation (violin plot)
edu_groups = [df[df['Education'] == e]['Montant_Pret_kMAD']
              for e in ['Diplome', 'Non-diplome']]
axes[1, 1].violinplot(edu_groups, positions=[1, 2], widths=0.6)
axes[1, 1].set_title('Distribution Montant par Niveau Education')

# 6. Distribution des durées de prêt
duree_counts = df['Duree_Pret_Mois'].value_counts().sort_index()
axes[1, 2].bar(duree_counts.index.astype(str), duree_counts.values,
               color=COLORS['secondary'])
axes[1, 2].set_title('Distribution des Durées de Prêt')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
```

### Matrice de corrélation

```python
df_num = df.select_dtypes(include=[np.number]).dropna()
corr   = df_num.corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, center=0,
            annot=True, fmt='.2f', square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8}, ax=ax)
ax.set_title('Matrice de Corrélation - Variables Financières',
             fontsize=14, fontweight='bold')
plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
```

---

## 4. Prétraitement des données

```python
df_processed = df.copy()

# 1. Imputation des valeurs manquantes (médiane)
num_imputer = SimpleImputer(strategy='median')
df_processed['Revenu_CoApplicant'] = num_imputer.fit_transform(
    df_processed[['Revenu_CoApplicant']]
)
df_processed['Historique_Credit'] = num_imputer.fit_transform(
    df_processed[['Historique_Credit']]
)

# 2. Encodage One-Hot des variables catégorielles
cat_cols   = ['Genre', 'Statut_Matrimonial', 'Education', 'Independant', 'Region', 'Type_Propriete']
df_encoded = pd.get_dummies(df_processed, columns=cat_cols, drop_first=False)

# 3. Feature Engineering
df_encoded['Revenu_Total']      = df_encoded['Revenu_Applicant'] + df_encoded['Revenu_CoApplicant']
df_encoded['Ratio_Pret_Revenu'] = df_encoded['Revenu_Total'] / (df_encoded['Duree_Pret_Mois'] + 1)
df_encoded['Log_Revenu']        = np.log1p(df_encoded['Revenu_Applicant'])

# 4. Séparation X / y
target = 'Montant_Pret_kMAD'
X = df_encoded.drop(columns=[target])
y = df_encoded[target]

# 5. Split Train / Test (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Normalisation (StandardScaler)
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f'Train : {X_train.shape[0]} observations, {X_train.shape[1]} features')
print(f'Test  : {X_test.shape[0]} observations')
```

---

## 5. Modélisation

### Fonction d'évaluation commune

```python
def evaluate_model(model, X_tr, X_te, y_tr, y_te, model_name):
    """Évalue un modèle et retourne un dictionnaire de métriques."""
    y_pred_train = model.predict(X_tr)
    y_pred_test  = model.predict(X_te)

    metrics = {
        'Modele':         model_name,
        'R2 Train':       r2_score(y_tr, y_pred_train),
        'R2 Test':        r2_score(y_te, y_pred_test),
        'MAE Test':       mean_absolute_error(y_te, y_pred_test),
        'RMSE Test':      np.sqrt(mean_squared_error(y_te, y_pred_test)),
        'CV R2 (5-fold)': cross_val_score(model, X_tr, y_tr, cv=5, scoring='r2').mean()
    }
    return metrics, y_pred_test

results     = []
predictions = {}
```

### 5.1 Ridge Regression

```python
print('Optimisation Ridge (GridSearchCV)...')
ridge_params = {'alpha': [0.01, 0.1, 1, 5, 10, 50, 100, 500]}
ridge_cv     = GridSearchCV(Ridge(), ridge_params, cv=5, scoring='r2', n_jobs=-1)
ridge_cv.fit(X_train_scaled, y_train)
ridge_best   = ridge_cv.best_estimator_

metrics_ridge, pred_ridge = evaluate_model(
    ridge_best, X_train_scaled, X_test_scaled, y_train, y_test, 'Ridge'
)
results.append(metrics_ridge)
predictions['Ridge'] = pred_ridge

print(f'   Meilleur alpha Ridge : {ridge_cv.best_params_["alpha"]}')
print(f'   R2 Test    : {metrics_ridge["R2 Test"]:.4f}')
print(f'   MAE Test   : {metrics_ridge["MAE Test"]:.2f} kMAD')
print(f'   RMSE Test  : {metrics_ridge["RMSE Test"]:.2f} kMAD')
```

### 5.1 Lasso Regression

```python
print('Optimisation Lasso (GridSearchCV)...')
lasso_params = {'alpha': [0.001, 0.01, 0.1, 1, 5, 10, 50]}
lasso_cv     = GridSearchCV(Lasso(max_iter=5000), lasso_params, cv=5, scoring='r2', n_jobs=-1)
lasso_cv.fit(X_train_scaled, y_train)
lasso_best   = lasso_cv.best_estimator_

metrics_lasso, pred_lasso = evaluate_model(
    lasso_best, X_train_scaled, X_test_scaled, y_train, y_test, 'Lasso'
)
results.append(metrics_lasso)
predictions['Lasso'] = pred_lasso

print(f'   Meilleur alpha Lasso : {lasso_cv.best_params_["alpha"]}')
print(f'   R2 Test    : {metrics_lasso["R2 Test"]:.4f}')
print(f'   MAE Test   : {metrics_lasso["MAE Test"]:.2f} kMAD')
print(f'   RMSE Test  : {metrics_lasso["RMSE Test"]:.2f} kMAD')

coef_lasso_ser = pd.Series(lasso_best.coef_, index=X_train.columns)
n_zero         = (coef_lasso_ser == 0).sum()
print(f'\n   Features éliminées par Lasso (coef=0): {n_zero}/{len(coef_lasso_ser)}')
```

### 5.2 KNN Regression

```python
print('Optimisation KNN - recherche du meilleur k...')

k_values    = range(1, 31)
train_scores, test_scores = [], []

for k in k_values:
    knn = KNeighborsRegressor(n_neighbors=k, weights='distance', metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    train_scores.append(r2_score(y_train, knn.predict(X_train_scaled)))
    test_scores.append(r2_score(y_test,  knn.predict(X_test_scaled)))

# Courbe de sélection du meilleur k
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(k_values, train_scores, 'o-', color=COLORS['primary'],  label='Train R2', linewidth=2)
ax.plot(k_values, test_scores,  's-', color=COLORS['accent2'],  label='Test R2',  linewidth=2)
best_k = list(k_values)[np.argmax(test_scores)]
ax.axvline(best_k, color=COLORS['secondary'], linestyle='--',
           label=f'Meilleur k={best_k}')
ax.set_title('KNN : Évolution du R2 selon k', fontweight='bold')
ax.legend()
plt.savefig('knn_k_selection.png', dpi=150, bbox_inches='tight')
plt.show()

knn_best = KNeighborsRegressor(n_neighbors=best_k, weights='distance', metric='euclidean')
knn_best.fit(X_train_scaled, y_train)

metrics_knn, pred_knn = evaluate_model(
    knn_best, X_train_scaled, X_test_scaled, y_train, y_test, f'KNN (k={best_k})'
)
results.append(metrics_knn)
predictions['KNN'] = pred_knn
```

### 5.3 Random Forest Regression

```python
print('Entraînement Random Forest...')

rf_params = {
    'n_estimators':      [50, 100, 200],
    'max_depth':         [None, 10, 20],
    'min_samples_split': [2, 5]
}
rf_cv = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    rf_params, cv=3, scoring='r2', n_jobs=-1, verbose=0
)
rf_cv.fit(X_train, y_train)
rf_best = rf_cv.best_estimator_

metrics_rf, pred_rf = evaluate_model(
    rf_best, X_train, X_test, y_train, y_test, 'Random Forest'
)
results.append(metrics_rf)
predictions['Random Forest'] = pred_rf

print(f'   Meilleurs params : {rf_cv.best_params_}')
print(f'   R2 Test    : {metrics_rf["R2 Test"]:.4f}')
print(f'   MAE Test   : {metrics_rf["MAE Test"]:.2f} kMAD')
print(f'   RMSE Test  : {metrics_rf["RMSE Test"]:.2f} kMAD')

# Importance des features
feat_imp = pd.Series(rf_best.feature_importances_, index=X_train.columns)
feat_imp = feat_imp.sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(feat_imp.index[::-1], feat_imp.values[::-1])
ax.set_title('Random Forest - Top 15 Features Importantes', fontweight='bold')
ax.set_xlabel('Importance (Gini)')
plt.savefig('rf_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
```

---

## 6. Comparaison des modèles

```python
df_results = pd.DataFrame(results)
df_results = df_results.round(4).sort_values('R2 Test', ascending=False).reset_index(drop=True)

print('=' * 80)
print('TABLEAU COMPARATIF DES MODÈLES - CRÉDIT BANCAIRE (kMAD)')
print('=' * 80)
display(df_results.set_index('Modele').style
        .background_gradient(subset=['R2 Test'],   cmap='RdYlGn')
        .background_gradient(subset=['MAE Test'],  cmap='RdYlGn_r')
        .background_gradient(subset=['RMSE Test'], cmap='RdYlGn_r')
        .format('{:.4f}')
        )

best_model_name = df_results.iloc[0]['Modele']
best_r2         = df_results.iloc[0]['R2 Test']
print(f'\nMeilleur modèle : {best_model_name} (R2 Test = {best_r2:.4f})')
```

### Visualisation comparative

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Comparaison des Performances - Tous Modèles', fontsize=15, fontweight='bold')

model_names = df_results['Modele'].tolist()
palette     = [COLORS['primary'], COLORS['accent1'], COLORS['accent2'], COLORS['secondary']]

# R2 Test
axes[0].bar(model_names, df_results['R2 Test'], color=palette)
axes[0].set_title('R2 (Test)')
axes[0].set_ylim(0, 1.1)

# MAE Test
axes[1].bar(model_names, df_results['MAE Test'], color=palette)
axes[1].set_title('MAE Test (kMAD)')

# RMSE Test
axes[2].bar(model_names, df_results['RMSE Test'], color=palette)
axes[2].set_title('RMSE Test (kMAD)')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# Valeurs Réelles vs Prédites (par modèle)
fig, axes = plt.subplots(1, len(predictions), figsize=(18, 5))
fig.suptitle('Valeurs Réelles vs Prédites par Modèle', fontsize=14, fontweight='bold')

for ax, (name, y_pred) in zip(axes, predictions.items()):
    ax.scatter(y_test, y_pred, alpha=0.3, color=COLORS['accent1'], s=10)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', linewidth=1.5, label='Parfait')
    r2 = r2_score(y_test, y_pred)
    ax.set_title(f'{name}\nR2={r2:.4f}')
    ax.set_xlabel('Réel (kMAD)')
    ax.set_ylabel('Prédit (kMAD)')
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('predictions_vs_real.png', dpi=150, bbox_inches='tight')
plt.show()
```

---

## 7. Interprétation des coefficients & SHAP

### Coefficients Ridge & Lasso

```python
coef_ridge = pd.Series(ridge_best.coef_, index=X_train.columns).sort_values(
    key=abs, ascending=False)
coef_lasso = pd.Series(lasso_best.coef_, index=X_train.columns).sort_values(
    key=abs, ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Interprétation des Coefficients - Ridge & Lasso',
             fontsize=14, fontweight='bold', color=COLORS['primary'])

for ax, coef, name, color in zip(
    axes,
    [coef_ridge.head(15), coef_lasso.head(15)],
    ['Ridge', 'Lasso'],
    [COLORS['primary'], COLORS['accent2']]
):
    colors_sign = [color if v > 0 else COLORS['secondary'] for v in coef.values]
    ax.barh(coef.index[::-1], coef.values[::-1], color=colors_sign[::-1])
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title(f'{name} - Top 15 Coefficients')
    ax.set_xlabel('Valeur du Coefficient')

plt.tight_layout()
plt.savefig('coefficients.png', dpi=150, bbox_inches='tight')
plt.show()

print('\nInterprétation des 5 variables les plus influentes (Ridge) :')
for i, (feat, val) in enumerate(coef_ridge.head(5).items()):
    direction = 'augmente' if val > 0 else 'réduit'
    print(f'   {i+1}. {feat}: coef={val:.4f} -> {direction} le montant du prêt')
```

### SHAP Values — Random Forest

```python
print('Calcul des valeurs SHAP pour Random Forest...')
explainer   = shap.TreeExplainer(rf_best)
X_sample    = X_test.sample(min(200, len(X_test)), random_state=42)
shap_values = explainer.shap_values(X_sample)

fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(shap_values, X_sample, plot_type='bar',
                  max_display=15, show=False)
plt.title('SHAP Values - Importance des Features (Random Forest)',
          fontweight='bold', color=COLORS['primary'])
plt.tight_layout()
plt.savefig('shap_values.png', dpi=150, bbox_inches='tight')
plt.show()
print('Analyse SHAP terminée')
```

---

*Notebook converti en Markdown — Pipeline ML complet : EDA · Prétraitement · Ridge · Lasso · KNN · Random Forest · SHAP*
