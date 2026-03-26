::::::::::::::::::::::::: {.cell .code execution_count="5" colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="87oIFX1emXVe" outputId="c864a295-c475-4ed1-be06-5aac8e0c3678"}
``` python
# ==================================================
# INSTALLATION DES LIBRAIRIES
# ==================================================
# !pip install kaggle qrcode[pil] shap matplotlib seaborn scikit-learn pandas numpy -q


# ==================================================
# IMPORTS
# ==================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import shap
import warnings
import os

from IPython.display import display

# Sklearn - Modeles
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

print('Imports reussis !')


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================
# OPTION A : Telechargement via Kaggle API
# Pour utiliser l'API Kaggle :
# 1. Creer un compte sur kaggle.com
# 2. Aller dans Account > API > Create New API Token
# 3. Uploader le fichier kaggle.json dans Colab
#
# from google.colab import files
# files.upload()
# !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
# !kaggle datasets download -d altruistdelhite04/loan-prediction-problem-dataset
# !unzip loan-prediction-problem-dataset.zip -d loan_data

# OPTION B : Generation de donnees synthetiques
# (contexte Maroc / Bank Al-Maghrib)

np.random.seed(42)
N = 2000

# Variables demographiques
genre        = np.random.choice(['Homme', 'Femme'], N, p=[0.65, 0.35])
marie        = np.random.choice(['Marie', 'Celibataire', 'Divorce'], N, p=[0.60, 0.30, 0.10])
dependants   = np.random.choice([0, 1, 2, 3], N, p=[0.35, 0.30, 0.25, 0.10])
education    = np.random.choice(['Diplome', 'Non-diplome'], N, p=[0.78, 0.22])
independant  = np.random.choice(['Oui', 'Non'], N, p=[0.15, 0.85])
region       = np.random.choice(['Casablanca', 'Rabat', 'Marrakech', 'Fes', 'Tanger'], N)

# Variables financieres (en dirhams)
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

# Variable cible : Montant du pret accorde (en milliers MAD)
base             = (0.40 * revenu_applicant + 0.20 * revenu_coapplicant) / 1000
bonus_credit     = historique_credit * 30
bonus_duree      = (duree_pret / 360) * 20
malus_dependants = dependants * 5
noise            = np.random.normal(0, 15, N)
montant_pret     = np.clip(base + bonus_credit + bonus_duree - malus_dependants + noise, 20, 500)

# Quelques valeurs manquantes pour realisme
idx_missing            = np.random.choice(N, size=int(N * 0.05), replace=False)
revenu_coapplicant     = revenu_coapplicant.astype(float)
revenu_coapplicant[idx_missing] = np.nan

idx_missing2              = np.random.choice(N, size=int(N * 0.03), replace=False)
historique_credit         = historique_credit.astype(float)
historique_credit[idx_missing2] = np.nan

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

print(f'Dataset genere : {df.shape[0]} observations, {df.shape[1]} variables')
print(f'\nVariable cible : Montant_Pret_kMAD (milliers MAD)')
print(f'   Min: {df.Montant_Pret_kMAD.min():.1f} kMAD'
      f' | Max: {df.Montant_Pret_kMAD.max():.1f} kMAD'
      f' | Moyenne: {df.Montant_Pret_kMAD.mean():.1f} kMAD')
display(df.head(10))


# ==================================================
# 3. EXPLORATION & ANALYSE EXPLORATOIRE (EDA)
# ==================================================

# --- Statistiques descriptives ---
print('=' * 60)
print('STATISTIQUES DESCRIPTIVES')
print('=' * 60)
display(df.describe())

print('\nValeurs manquantes par colonne :')
missing     = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df  = pd.DataFrame({'Manquants': missing, 'Pourcentage (%)': missing_pct})
display(missing_df[missing_df['Manquants'] > 0])


# --- Visualisations EDA ---
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Analyse Exploratoire - Credit Bancaire (Maroc)',
             fontsize=16, fontweight='bold', color=COLORS['primary'], y=1.02)

# 1. Distribution de la variable cible
axes[0, 0].hist(df['Montant_Pret_kMAD'], bins=40, color=COLORS['primary'],
                edgecolor='white', linewidth=0.5, alpha=0.85)
axes[0, 0].set_title('Distribution du Montant de Pret')
axes[0, 0].set_xlabel('Montant (kMAD)')
axes[0, 0].set_ylabel('Frequence')
axes[0, 0].axvline(df['Montant_Pret_kMAD'].mean(), color=COLORS['secondary'],
                   linestyle='--', linewidth=2,
                   label=f"Moyenne: {df['Montant_Pret_kMAD'].mean():.1f}")
axes[0, 0].legend()

# 2. Revenu Applicant vs Montant Pret
axes[0, 1].scatter(df['Revenu_Applicant'] / 1000, df['Montant_Pret_kMAD'],
                   alpha=0.3, color=COLORS['accent1'], s=15)
axes[0, 1].set_title('Revenu vs Montant du Pret')
axes[0, 1].set_xlabel('Revenu Applicant (kMAD)')
axes[0, 1].set_ylabel('Montant Pret (kMAD)')

# 3. Montant par historique credit
df.boxplot(column='Montant_Pret_kMAD', by='Historique_Credit', ax=axes[0, 2],
           boxprops=dict(color=COLORS['primary']),
           medianprops=dict(color=COLORS['secondary'], linewidth=2),
           whiskerprops=dict(color=COLORS['primary']),
           flierprops=dict(marker='o', color=COLORS['accent2'], alpha=0.3, markersize=3))
axes[0, 2].set_title('Montant par Historique Credit')
axes[0, 2].set_xlabel('Historique Credit (0=Mauvais, 1=Bon)')
plt.sca(axes[0, 2])
plt.title('Montant par Historique Credit')

# 4. Montant moyen par region
moy_region = df.groupby('Region')['Montant_Pret_kMAD'].mean().sort_values(ascending=True)
bars = axes[1, 0].barh(moy_region.index, moy_region.values,
                       color=COLORS['accent1'], edgecolor='white')
axes[1, 0].set_title('Montant Moyen par Region')
axes[1, 0].set_xlabel('Montant Moyen (kMAD)')
for bar, val in zip(bars, moy_region.values):
    axes[1, 0].text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    f'{val:.1f}', va='center', fontsize=10)

# 5. Distribution par Education
edu_groups = [df[df['Education'] == e]['Montant_Pret_kMAD']
              for e in ['Diplome', 'Non-diplome']]
axes[1, 1].violinplot(edu_groups, positions=[1, 2], widths=0.6)
axes[1, 1].set_xticks([1, 2])
axes[1, 1].set_xticklabels(['Diplome', 'Non-diplome'])
axes[1, 1].set_title('Distribution Montant par Niveau Education')
axes[1, 1].set_ylabel('Montant Pret (kMAD)')

# 6. Duree du pret
duree_counts = df['Duree_Pret_Mois'].value_counts().sort_index()
axes[1, 2].bar(duree_counts.index.astype(str), duree_counts.values,
               color=COLORS['secondary'], edgecolor='white')
axes[1, 2].set_title('Distribution des Durees de Pret')
axes[1, 2].set_xlabel('Duree (Mois)')
axes[1, 2].set_ylabel('Nombre de Dossiers')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print('Visualisations EDA generees')


# --- Matrice de correlation ---
df_num = df.select_dtypes(include=[np.number]).dropna()
corr   = df_num.corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, center=0,
            annot=True, fmt='.2f', square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8}, ax=ax)
ax.set_title('Matrice de Correlation - Variables Financieres',
             fontsize=14, fontweight='bold', pad=15, color=COLORS['primary'])
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.show()


# ==================================================
# 4. PRETRAITEMENT DES DONNEES
# ==================================================

df_processed = df.copy()

# 1. Imputation des valeurs manquantes
num_imputer = SimpleImputer(strategy='median')
df_processed['Revenu_CoApplicant'] = num_imputer.fit_transform(
    df_processed[['Revenu_CoApplicant']]
)
df_processed['Historique_Credit'] = num_imputer.fit_transform(
    df_processed[['Historique_Credit']]
)

# 2. Encodage des variables categorielles
cat_cols   = ['Genre', 'Statut_Matrimonial', 'Education', 'Independant', 'Region', 'Type_Propriete']
df_encoded = pd.get_dummies(df_processed, columns=cat_cols, drop_first=False)

# 3. Feature Engineering
df_encoded['Revenu_Total']      = df_encoded['Revenu_Applicant'] + df_encoded['Revenu_CoApplicant']
df_encoded['Ratio_Pret_Revenu'] = df_encoded['Revenu_Total'] / (df_encoded['Duree_Pret_Mois'] + 1)
df_encoded['Log_Revenu']        = np.log1p(df_encoded['Revenu_Applicant'])

# 4. Separation X / y
target = 'Montant_Pret_kMAD'
X = df_encoded.drop(columns=[target])
y = df_encoded[target]

# 5. Split Train / Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Normalisation
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print('Donnees pretraitees :')
print(f'   Train : {X_train.shape[0]} observations, {X_train.shape[1]} features')
print(f'   Test  : {X_test.shape[0]} observations')
print(f'   Features apres encoding : {X_train.shape[1]}')


# ==================================================
# 5. MODELISATION
# ==================================================

def evaluate_model(model, X_tr, X_te, y_tr, y_te, model_name):
    """Evalue un modele et retourne un dictionnaire de metriques."""
    y_pred_train = model.predict(X_tr)
    y_pred_test  = model.predict(X_te)

    metrics = {
        'Modele':        model_name,
        'R2 Train':      r2_score(y_tr, y_pred_train),
        'R2 Test':       r2_score(y_te, y_pred_test),
        'MAE Test':      mean_absolute_error(y_te, y_pred_test),
        'RMSE Test':     np.sqrt(mean_squared_error(y_te, y_pred_test)),
        'CV R2 (5-fold)': cross_val_score(model, X_tr, y_tr, cv=5, scoring='r2').mean()
    }
    return metrics, y_pred_test

results     = []
predictions = {}
print('Fonction d\'evaluation definie')


# --- 5.1 Ridge Regression ---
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


# --- Lasso Regression ---
print('\nOptimisation Lasso (GridSearchCV)...')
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
print(f'\n   Features eliminees par Lasso (coef=0): {n_zero}/{len(coef_lasso_ser)}')


# --- 5.2 KNN Regression ---
print('Optimisation KNN - recherche du meilleur k...')

k_values    = range(1, 31)
train_scores, test_scores = [], []

for k in k_values:
    knn = KNeighborsRegressor(n_neighbors=k, weights='distance', metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    train_scores.append(r2_score(y_train, knn.predict(X_train_scaled)))
    test_scores.append(r2_score(y_test,  knn.predict(X_test_scaled)))

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(k_values, train_scores, 'o-', color=COLORS['primary'],  label='Train R2', linewidth=2)
ax.plot(k_values, test_scores,  's-', color=COLORS['accent2'],  label='Test R2',  linewidth=2)
best_k = list(k_values)[np.argmax(test_scores)]
ax.axvline(best_k, color=COLORS['secondary'], linestyle='--', linewidth=1.5,
           label=f'Meilleur k={best_k}')
ax.set_xlabel('Nombre de voisins k')
ax.set_ylabel('Score R2')
ax.set_title('KNN : Evolution du R2 selon k', fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('knn_k_selection.png', dpi=150, bbox_inches='tight')
plt.show()

knn_best = KNeighborsRegressor(n_neighbors=best_k, weights='distance', metric='euclidean')
knn_best.fit(X_train_scaled, y_train)

metrics_knn, pred_knn = evaluate_model(
    knn_best, X_train_scaled, X_test_scaled, y_train, y_test, f'KNN (k={best_k})'
)
results.append(metrics_knn)
predictions['KNN'] = pred_knn

print(f'   Meilleur k : {best_k}')
print(f'   R2 Test    : {metrics_knn["R2 Test"]:.4f}')
print(f'   MAE Test   : {metrics_knn["MAE Test"]:.2f} kMAD')
print(f'   RMSE Test  : {metrics_knn["RMSE Test"]:.2f} kMAD')


# --- 5.3 Random Forest Regression ---
print('Entrainement Random Forest...')

rf_params = {
    'n_estimators':    [50, 100, 200],
    'max_depth':       [None, 10, 20],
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

# Feature Importance
feat_imp = pd.Series(rf_best.feature_importances_, index=X_train.columns)
feat_imp = feat_imp.sort_values(ascending=False).head(15)

fig, ax  = plt.subplots(figsize=(10, 6))
colors_grad = [COLORS['primary'] if i < 3 else COLORS['accent1']
               if i < 8 else COLORS['accent3'] for i in range(len(feat_imp))]
bars = ax.barh(feat_imp.index[::-1], feat_imp.values[::-1], color=colors_grad[::-1])
ax.set_title('Random Forest - Top 15 Features Importantes', fontweight='bold')
ax.set_xlabel('Importance (Gini)')
for bar, val in zip(bars, feat_imp.values[::-1]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('rf_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()


# ==================================================
# 6. COMPARAISON DES MODELES
# ==================================================
df_results = pd.DataFrame(results)
df_results = df_results.round(4)
df_results = df_results.sort_values('R2 Test', ascending=False).reset_index(drop=True)

print('=' * 80)
print('TABLEAU COMPARATIF DES MODELES - CREDIT BANCAIRE (kMAD)')
print('=' * 80)
display(df_results.set_index('Modele').style
        .background_gradient(subset=['R2 Test'],   cmap='RdYlGn')
        .background_gradient(subset=['MAE Test'],  cmap='RdYlGn_r')
        .background_gradient(subset=['RMSE Test'], cmap='RdYlGn_r')
        .format('{:.4f}')
        )

best_model_name = df_results.iloc[0]['Modele']
best_r2         = df_results.iloc[0]['R2 Test']
print(f'\nMeilleur modele : {best_model_name} (R2 Test = {best_r2:.4f})')


# --- Visualisation comparative ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Comparaison des Performances - Tous Modeles',
             fontsize=15, fontweight='bold', color=COLORS['primary'])

model_names = df_results['Modele'].tolist()
palette     = [COLORS['primary'], COLORS['accent1'], COLORS['accent2'], COLORS['secondary']]

# R2 Test
bars = axes[0].bar(model_names, df_results['R2 Test'], color=palette, edgecolor='white')
axes[0].set_title('R2 (Test)')
axes[0].set_ylim(0, 1.1)
for bar, val in zip(bars, df_results['R2 Test']):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', fontweight='bold', fontsize=11)
axes[0].tick_params(axis='x', rotation=20)

# MAE Test
bars2 = axes[1].bar(model_names, df_results['MAE Test'], color=palette, edgecolor='white')
axes[1].set_title('MAE Test (kMAD)')
for bar, val in zip(bars2, df_results['MAE Test']):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                 f'{val:.2f}', ha='center', fontweight='bold', fontsize=11)
axes[1].tick_params(axis='x', rotation=20)

# RMSE Test
bars3 = axes[2].bar(model_names, df_results['RMSE Test'], color=palette, edgecolor='white')
axes[2].set_title('RMSE Test (kMAD)')
for bar, val in zip(bars3, df_results['RMSE Test']):
    axes[2].text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                 f'{val:.2f}', ha='center', fontweight='bold', fontsize=11)
axes[2].tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# Valeurs Reelles vs Predites
fig, axes = plt.subplots(1, len(predictions), figsize=(18, 5))
fig.suptitle('Valeurs Reelles vs Predites par Modele', fontsize=14, fontweight='bold')

for ax, (name, y_pred) in zip(axes, predictions.items()):
    ax.scatter(y_test, y_pred, alpha=0.3, color=COLORS['accent1'], s=10)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', linewidth=1.5, label='Parfait')
    r2 = r2_score(y_test, y_pred)
    ax.set_title(f'{name}\nR2={r2:.4f}')
    ax.set_xlabel('Reel (kMAD)')
    ax.set_ylabel('Predit (kMAD)')
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('predictions_vs_real.png', dpi=150, bbox_inches='tight')
plt.show()


# ==================================================
# 7. INTERPRETATION DES COEFFICIENTS
# ==================================================

# Coefficients Ridge & Lasso
coef_ridge = pd.Series(ridge_best.coef_, index=X_train.columns).sort_values(
    key=abs, ascending=False)
coef_lasso = pd.Series(lasso_best.coef_, index=X_train.columns).sort_values(
    key=abs, ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Interpretation des Coefficients - Ridge & Lasso',
             fontsize=14, fontweight='bold', color=COLORS['primary'])

for ax, coef, name, color in zip(
    axes,
    [coef_ridge.head(15), coef_lasso.head(15)],
    ['Ridge', 'Lasso'],
    [COLORS['primary'], COLORS['accent2']]
):
    colors_sign = [color if v > 0 else COLORS['secondary'] for v in coef.values]
    ax.barh(coef.index[::-1], coef.values[::-1], color=colors_sign[::-1], edgecolor='white')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title(f'{name} - Top 15 Coefficients')
    ax.set_xlabel('Valeur du Coefficient')

plt.tight_layout()
plt.savefig('coefficients.png', dpi=150, bbox_inches='tight')
plt.show()

print('\nInterpretation des 5 variables les plus influentes (Ridge) :')
for i, (feat, val) in enumerate(coef_ridge.head(5).items()):
    direction = 'augmente' if val > 0 else 'reduit'
    print(f'   {i+1}. {feat}: coef={val:.4f} -> {direction} le montant du pret')


# --- SHAP Values - Random Forest ---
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
print('Analyse SHAP terminee')
```

::: {.output .stream .stdout}
    Imports reussis !
    Dataset genere : 2000 observations, 12 variables

    Variable cible : Montant_Pret_kMAD (milliers MAD)
       Min: 223.7 kMAD | Max: 500.0 kMAD | Moyenne: 495.5 kMAD
:::

::: {.output .display_data}
``` json
{"summary":"{\n  \"name\": \"print('Analyse SHAP terminee')\",\n  \"rows\": 10,\n  \"fields\": [\n    {\n      \"column\": \"Genre\",\n      \"properties\": {\n        \"dtype\": \"category\",\n        \"num_unique_values\": 2,\n        \"samples\": [\n          \"Femme\",\n          \"Homme\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Statut_Matrimonial\",\n      \"properties\": {\n        \"dtype\": \"category\",\n        \"num_unique_values\": 3,\n        \"samples\": [\n          \"Marie\",\n          \"Divorce\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Dependants\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 0,\n        \"min\": 0,\n        \"max\": 2,\n        \"num_unique_values\": 3,\n        \"samples\": [\n          1,\n          2\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Education\",\n      \"properties\": {\n        \"dtype\": \"category\",\n        \"num_unique_values\": 2,\n        \"samples\": [\n          \"Non-diplome\",\n          \"Diplome\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Independant\",\n      \"properties\": {\n        \"dtype\": \"category\",\n        \"num_unique_values\": 2,\n        \"samples\": [\n          \"Oui\",\n          \"Non\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Region\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 5,\n        \"samples\": [\n          \"Rabat\",\n          \"Casablanca\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Revenu_Applicant\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 1487729,\n        \"min\": 664600,\n        \"max\": 4960000,\n        \"num_unique_values\": 10,\n        \"samples\": [\n          1801400,\n          2487100\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Revenu_CoApplicant\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 1614747.4707623275,\n        \"min\": 0.0,\n        \"max\": 4996600.0,\n        \"num_unique_values\": 8,\n        \"samples\": [\n          815400.0,\n          1041900.0\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Duree_Pret_Mois\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 89,\n        \"min\": 120,\n        \"max\": 360,\n        \"num_unique_values\": 5,\n        \"samples\": [\n          180,\n          240\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Historique_Credit\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 0.0,\n        \"min\": 1.0,\n        \"max\": 1.0,\n        \"num_unique_values\": 1,\n        \"samples\": [\n          1.0\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Type_Propriete\",\n      \"properties\": {\n        \"dtype\": \"category\",\n        \"num_unique_values\": 3,\n        \"samples\": [\n          \"Urbain\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Montant_Pret_kMAD\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 57.58507619166619,\n        \"min\": 317.9,\n        \"max\": 500.0,\n        \"num_unique_values\": 2,\n        \"samples\": [\n          317.9\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    }\n  ]\n}","type":"dataframe"}
```
:::

::: {.output .stream .stdout}
    ============================================================
    STATISTIQUES DESCRIPTIVES
    ============================================================
:::

::: {.output .display_data}
``` json
{"summary":"{\n  \"name\": \"print('Analyse SHAP terminee')\",\n  \"rows\": 8,\n  \"fields\": [\n    {\n      \"column\": \"Dependants\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 706.699596393332,\n        \"min\": 0.0,\n        \"max\": 2000.0,\n        \"num_unique_values\": 7,\n        \"samples\": [\n          2000.0,\n          1.08,\n          2.0\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Revenu_Applicant\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 5723529.807111165,\n        \"min\": 2000.0,\n        \"max\": 17762900.0,\n        \"num_unique_values\": 8,\n        \"samples\": [\n          3231049.2,\n          2737200.0,\n          2000.0\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Revenu_CoApplicant\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 4115623.381037516,\n        \"min\": 0.0,\n        \"max\": 12164600.0,\n        \"num_unique_values\": 7,\n        \"samples\": [\n          1900.0,\n          1024286.4210526316,\n          1544825.0\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Duree_Pret_Mois\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 641.2184956591499,\n        \"min\": 60.0,\n        \"max\": 2000.0,\n        \"num_unique_values\": 8,\n        \"samples\": [\n          237.51,\n          240.0,\n          2000.0\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Historique_Credit\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 685.6307074744276,\n        \"min\": 0.0,\n        \"max\": 1940.0,\n        \"num_unique_values\": 5,\n        \"samples\": [\n          0.8381443298969072,\n          1.0,\n          0.36841332120132275\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Montant_Pret_kMAD\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 595.5311884163099,\n        \"min\": 25.141239811654735,\n        \"max\": 2000.0,\n        \"num_unique_values\": 5,\n        \"samples\": [\n          495.47704999999996,\n          500.0,\n          25.141239811654735\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    }\n  ]\n}","type":"dataframe"}
```
:::

::: {.output .stream .stdout}

    Valeurs manquantes par colonne :
:::

::: {.output .display_data}
``` json
{"summary":"{\n  \"name\": \"print('Analyse SHAP terminee')\",\n  \"rows\": 2,\n  \"fields\": [\n    {\n      \"column\": \"Manquants\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 28,\n        \"min\": 60,\n        \"max\": 100,\n        \"num_unique_values\": 2,\n        \"samples\": [\n          60,\n          100\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Pourcentage (%)\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 1.4142135623730951,\n        \"min\": 3.0,\n        \"max\": 5.0,\n        \"num_unique_values\": 2,\n        \"samples\": [\n          3.0,\n          5.0\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    }\n  ]\n}","type":"dataframe"}
```
:::

::: {.output .display_data}
![](e61d289e035b8e1b61e1b691dc84ed1b9c655d0d.png)
:::

::: {.output .stream .stdout}
    Visualisations EDA generees
:::

::: {.output .display_data}
![](fe3cdbb9c41eda864c9bc7c5a3761f1c8de2b8e9.png)
:::

::: {.output .stream .stdout}
    Donnees pretraitees :
       Train : 1600 observations, 25 features
       Test  : 400 observations
       Features apres encoding : 25
    Fonction d'evaluation definie
    Optimisation Ridge (GridSearchCV)...
       Meilleur alpha Ridge : 50
       R2 Test    : 0.2656
       MAE Test   : 11.40 kMAD
       RMSE Test  : 22.54 kMAD

    Optimisation Lasso (GridSearchCV)...
       Meilleur alpha Lasso : 0.1
       R2 Test    : 0.2789
       MAE Test   : 11.75 kMAD
       RMSE Test  : 22.34 kMAD

       Features eliminees par Lasso (coef=0): 8/25
    Optimisation KNN - recherche du meilleur k...
:::

::: {.output .display_data}
![](8c5a40f006f9e48ebe7629082526666aff2e7541.png)
:::

::: {.output .stream .stdout}
       Meilleur k : 20
       R2 Test    : 0.1840
       MAE Test   : 6.70 kMAD
       RMSE Test  : 23.76 kMAD
    Entrainement Random Forest...
       Meilleurs params : {'max_depth': 10, 'min_samples_split': 2, 'n_estimators': 200}
       R2 Test    : 0.9520
       MAE Test   : 1.14 kMAD
       RMSE Test  : 5.77 kMAD
:::

::: {.output .display_data}
![](b1677f26a747a5142925808a28485fa0eecb49d4.png)
:::

::: {.output .stream .stdout}
    ================================================================================
    TABLEAU COMPARATIF DES MODELES - CREDIT BANCAIRE (kMAD)
    ================================================================================
:::

::: {.output .display_data}
<style type="text/css">
#T_67d8c_row0_col1, #T_67d8c_row0_col2, #T_67d8c_row0_col3 {
  background-color: #006837;
  color: #f1f1f1;
}
#T_67d8c_row1_col1 {
  background-color: #dd3d2d;
  color: #f1f1f1;
}
#T_67d8c_row1_col2, #T_67d8c_row3_col1, #T_67d8c_row3_col3 {
  background-color: #a50026;
  color: #f1f1f1;
}
#T_67d8c_row1_col3 {
  background-color: #cc2627;
  color: #f1f1f1;
}
#T_67d8c_row2_col1 {
  background-color: #d93429;
  color: #f1f1f1;
}
#T_67d8c_row2_col2 {
  background-color: #b50f26;
  color: #f1f1f1;
}
#T_67d8c_row2_col3 {
  background-color: #c62027;
  color: #f1f1f1;
}
#T_67d8c_row3_col2 {
  background-color: #fff7b2;
  color: #000000;
}
</style>
<table id="T_67d8c" class="dataframe">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_67d8c_level0_col0" class="col_heading level0 col0" >R2 Train</th>
      <th id="T_67d8c_level0_col1" class="col_heading level0 col1" >R2 Test</th>
      <th id="T_67d8c_level0_col2" class="col_heading level0 col2" >MAE Test</th>
      <th id="T_67d8c_level0_col3" class="col_heading level0 col3" >RMSE Test</th>
      <th id="T_67d8c_level0_col4" class="col_heading level0 col4" >CV R2 (5-fold)</th>
    </tr>
    <tr>
      <th class="index_name level0" >Modele</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
      <th class="blank col4" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_67d8c_level0_row0" class="row_heading level0 row0" >Random Forest</th>
      <td id="T_67d8c_row0_col0" class="data row0 col0" >0.9938</td>
      <td id="T_67d8c_row0_col1" class="data row0 col1" >0.9520</td>
      <td id="T_67d8c_row0_col2" class="data row0 col2" >1.1387</td>
      <td id="T_67d8c_row0_col3" class="data row0 col3" >5.7654</td>
      <td id="T_67d8c_row0_col4" class="data row0 col4" >0.9435</td>
    </tr>
    <tr>
      <th id="T_67d8c_level0_row1" class="row_heading level0 row1" >Lasso</th>
      <td id="T_67d8c_row1_col0" class="data row1 col0" >0.2841</td>
      <td id="T_67d8c_row1_col1" class="data row1 col1" >0.2789</td>
      <td id="T_67d8c_row1_col2" class="data row1 col2" >11.7545</td>
      <td id="T_67d8c_row1_col3" class="data row1 col3" >22.3358</td>
      <td id="T_67d8c_row1_col4" class="data row1 col4" >0.1730</td>
    </tr>
    <tr>
      <th id="T_67d8c_level0_row2" class="row_heading level0 row2" >Ridge</th>
      <td id="T_67d8c_row2_col0" class="data row2 col0" >0.2733</td>
      <td id="T_67d8c_row2_col1" class="data row2 col1" >0.2656</td>
      <td id="T_67d8c_row2_col2" class="data row2 col2" >11.3982</td>
      <td id="T_67d8c_row2_col3" class="data row2 col3" >22.5417</td>
      <td id="T_67d8c_row2_col4" class="data row2 col4" >0.1725</td>
    </tr>
    <tr>
      <th id="T_67d8c_level0_row3" class="row_heading level0 row3" >KNN (k=20)</th>
      <td id="T_67d8c_row3_col0" class="data row3 col0" >1.0000</td>
      <td id="T_67d8c_row3_col1" class="data row3 col1" >0.1840</td>
      <td id="T_67d8c_row3_col2" class="data row3 col2" >6.7020</td>
      <td id="T_67d8c_row3_col3" class="data row3 col3" >23.7607</td>
      <td id="T_67d8c_row3_col4" class="data row3 col4" >0.2225</td>
    </tr>
  </tbody>
</table>
:::

::: {.output .stream .stdout}

    Meilleur modele : Random Forest (R2 Test = 0.9520)
:::

::: {.output .display_data}
![](5d4108782781aade8ae1bcebd758c8e9c50370b6.png)
:::

::: {.output .display_data}
![](a591d1bcccb8665c7f2e2d225b46dcaf71b6aea2.png)
:::

::: {.output .display_data}
![](b4213fbde91782f3a4f8396f2345c81c50ae4c18.png)
:::

::: {.output .stream .stdout}

    Interpretation des 5 variables les plus influentes (Ridge) :
       1. Log_Revenu: coef=22.4398 -> augmente le montant du pret
       2. Revenu_Applicant: coef=-9.8671 -> reduit le montant du pret
       3. Revenu_Total: coef=-6.0297 -> reduit le montant du pret
       4. Revenu_CoApplicant: coef=4.4784 -> augmente le montant du pret
       5. Statut_Matrimonial_Marie: coef=2.0522 -> augmente le montant du pret
    Calcul des valeurs SHAP pour Random Forest...
:::

::: {.output .display_data}
![](4b97d059d1856d0afa35881c4a86f77298a2d057.png)
:::

::: {.output .stream .stdout}
    Analyse SHAP terminee
:::
:::::::::::::::::::::::::
