
# ===============================
# 1. LIBRERÍAS
# ===============================
import os
import zipfile
import warnings
from pathlib import Path

# Evitar ruido excesivo, pero no ocultar todo
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("default", category=ConvergenceWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    balanced_accuracy_score
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# XGBoost opcional
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
    print("XGBoost no está instalado. En Colab puedes ejecutar: !pip install xgboost")


# ===============================
# 2. CARGA DE DATOS
# ===============================
POSSIBLE_ZIPS = ["titanic.zip", "titanic(1).zip"]
TRAIN_CSV = "train.csv"

for zip_name in POSSIBLE_ZIPS:
    if os.path.exists(zip_name):
        with zipfile.ZipFile(zip_name, "r") as z:
            z.extractall(".")
        print(f"Archivo {zip_name} descomprimido correctamente.")
        break

if not os.path.exists(TRAIN_CSV):
    raise FileNotFoundError(
        "No se encontró train.csv. Sube titanic.zip, titanic(1).zip o train.csv al entorno de Colab."
    )

output_dir = Path("outputs_titanic_ml")
output_dir.mkdir(exist_ok=True)

df = pd.read_csv(TRAIN_CSV)
print("Dimensiones del dataset:", df.shape)
print(df.head())


# ===============================
# 3. PREPARACIÓN DE DATOS
# ===============================
data = df.copy()

# Variables derivadas
data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
data["IsAlone"] = (data["FamilySize"] == 1).astype(int)

# Extraer título desde el nombre
data["Title"] = data["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Unknown")
rare_titles = [
    "Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev",
    "Sir", "Jonkheer", "Dona"
]
data["Title"] = data["Title"].replace(rare_titles, "Rare")
data["Title"] = data["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})

# Selección de variables
target = "Survived"
features = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
    "FamilySize", "IsAlone", "Title"
]

X = data[features]
y = data[target]

# Train / Validation
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Train:", X_train.shape, "Validation:", X_val.shape)


# ===============================
# 4. PREPROCESAMIENTO
# ===============================
numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"]
categorical_features = ["Sex", "Embarked", "Title"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ===============================
# 5. FUNCIONES AUXILIARES
# ===============================
def compute_ks(y_true, y_score):
    """Calcula el estadístico KS ordenando por score descendente."""
    order = np.argsort(-np.array(y_score))
    y_true_sorted = np.array(y_true)[order]
    positives = (y_true_sorted == 1).astype(int)
    negatives = (y_true_sorted == 0).astype(int)
    cum_pos = np.cumsum(positives) / max(positives.sum(), 1)
    cum_neg = np.cumsum(negatives) / max(negatives.sum(), 1)
    ks = np.max(np.abs(cum_pos - cum_neg))
    return float(ks)


def evaluate_model(model, X_tr, y_tr, X_te, y_te, model_name):
    model.fit(X_tr, y_tr)

    pred_tr = model.predict(X_tr)
    pred_te = model.predict(X_te)

    if hasattr(model, "predict_proba"):
        prob_tr = model.predict_proba(X_tr)[:, 1]
        prob_te = model.predict_proba(X_te)[:, 1]
    else:
        prob_tr = pred_tr
        prob_te = pred_te

    tn, fp, fn, tp = confusion_matrix(y_te, pred_te).ravel()
    specificity = tn / max((tn + fp), 1)

    results = {
        "Modelo": model_name,
        "Accuracy_train": accuracy_score(y_tr, pred_tr),
        "Precision_train": precision_score(y_tr, pred_tr, zero_division=0),
        "Recall_train": recall_score(y_tr, pred_tr, zero_division=0),
        "F1_train": f1_score(y_tr, pred_tr, zero_division=0),
        "AUC_train": roc_auc_score(y_tr, prob_tr),
        "KS_train": compute_ks(y_tr, prob_tr),

        "Accuracy_val": accuracy_score(y_te, pred_te),
        "BalancedAccuracy_val": balanced_accuracy_score(y_te, pred_te),
        "Precision_val": precision_score(y_te, pred_te, zero_division=0),
        "Recall_val": recall_score(y_te, pred_te, zero_division=0),
        "Specificity_val": specificity,
        "F1_val": f1_score(y_te, pred_te, zero_division=0),
        "AUC_val": roc_auc_score(y_te, prob_te),
        "KS_val": compute_ks(y_te, prob_te),
    }
    return model, results


def get_feature_names_from_pipeline(fitted_pipeline, numeric_features, categorical_features):
    feature_names_num = list(numeric_features)
    feature_names_cat = fitted_pipeline.named_steps["preprocessor"] \
        .named_transformers_["cat"] \
        .named_steps["onehot"] \
        .get_feature_names_out(categorical_features)
    return feature_names_num + list(feature_names_cat)


# ===============================
# 6. MODELOS BASE
# ===============================
models = {}

# 1) Modelo penalizado: Elastic Net
penalized_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        l1_ratio=0.5,
        C=1.0,
        max_iter=5000,
        random_state=42
    ))
])

# 2) Random Forest
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    ))
])

# 3) XGBoost
if XGB_AVAILABLE:
    xgb_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42
        ))
    ])
else:
    xgb_model = None

# 4) Red Neuronal
mlp_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=0.001,
        learning_rate_init=0.001,
        max_iter=1500,
        random_state=42
    ))
])

base_results = []

models["ElasticNet_Logistic"], res = evaluate_model(
    penalized_model, X_train, y_train, X_val, y_val, "ElasticNet_Logistic"
)
base_results.append(res)

models["RandomForest"], res = evaluate_model(
    rf_model, X_train, y_train, X_val, y_val, "RandomForest"
)
base_results.append(res)

if xgb_model is not None:
    models["XGBoost"], res = evaluate_model(
        xgb_model, X_train, y_train, X_val, y_val, "XGBoost"
    )
    base_results.append(res)

models["NeuralNet"], res = evaluate_model(
    mlp_model, X_train, y_train, X_val, y_val, "NeuralNet"
)
base_results.append(res)

results_base_df = pd.DataFrame(base_results).sort_values("AUC_val", ascending=False)
print("\nResultados modelos base:")
print(results_base_df)


# ===============================
# 7. OPTIMIZACIÓN DE HIPERPARÁMETROS
# ===============================
optimized_results = []
optimized_models = {}
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 7.1 Elastic Net Logistic
param_grid_log = {
    "classifier__C": [0.01, 0.1, 1, 10],
    "classifier__l1_ratio": [0.2, 0.5, 0.8]
}
grid_log = GridSearchCV(
    penalized_model,
    param_grid=param_grid_log,
    scoring="roc_auc",
    cv=cv_strategy,
    n_jobs=-1
)
grid_log.fit(X_train, y_train)
best_log = grid_log.best_estimator_
optimized_models["ElasticNet_Logistic"], res = evaluate_model(
    best_log, X_train, y_train, X_val, y_val, "ElasticNet_Logistic_Optimized"
)
optimized_results.append(res)

# 7.2 Random Forest
param_grid_rf = {
    "classifier__n_estimators": [200, 300, 500],
    "classifier__max_depth": [None, 4, 6, 8],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4]
}
grid_rf = RandomizedSearchCV(
    rf_model,
    param_distributions=param_grid_rf,
    n_iter=15,
    scoring="roc_auc",
    cv=cv_strategy,
    random_state=42,
    n_jobs=-1
)
grid_rf.fit(X_train, y_train)
best_rf = grid_rf.best_estimator_
optimized_models["RandomForest"], res = evaluate_model(
    best_rf, X_train, y_train, X_val, y_val, "RandomForest_Optimized"
)
optimized_results.append(res)

# 7.3 XGBoost
if xgb_model is not None:
    param_grid_xgb = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [3, 4, 5],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__subsample": [0.8, 0.9, 1.0],
        "classifier__colsample_bytree": [0.8, 0.9, 1.0]
    }
    grid_xgb = RandomizedSearchCV(
        xgb_model,
        param_distributions=param_grid_xgb,
        n_iter=12,
        scoring="roc_auc",
        cv=cv_strategy,
        random_state=42,
        n_jobs=-1
    )
    grid_xgb.fit(X_train, y_train)
    best_xgb = grid_xgb.best_estimator_
    optimized_models["XGBoost"], res = evaluate_model(
        best_xgb, X_train, y_train, X_val, y_val, "XGBoost_Optimized"
    )
    optimized_results.append(res)

# 7.4 Red Neuronal
param_grid_mlp = {
    "classifier__hidden_layer_sizes": [(16,), (32, 16), (64, 32)],
    "classifier__alpha": [0.0001, 0.001, 0.01],
    "classifier__learning_rate_init": [0.0005, 0.001, 0.005]
}
grid_mlp = RandomizedSearchCV(
    mlp_model,
    param_distributions=param_grid_mlp,
    n_iter=8,
    scoring="roc_auc",
    cv=cv_strategy,
    random_state=42,
    n_jobs=-1
)
grid_mlp.fit(X_train, y_train)
best_mlp = grid_mlp.best_estimator_
optimized_models["NeuralNet"], res = evaluate_model(
    best_mlp, X_train, y_train, X_val, y_val, "NeuralNet_Optimized"
)
optimized_results.append(res)

results_opt_df = pd.DataFrame(optimized_results).sort_values("AUC_val", ascending=False)
print("\nResultados modelos optimizados:")
print(results_opt_df)

print("\nMejores parámetros ElasticNet:", grid_log.best_params_)
print("Mejores parámetros RandomForest:", grid_rf.best_params_)
if XGB_AVAILABLE:
    print("Mejores parámetros XGBoost:", grid_xgb.best_params_)
print("Mejores parámetros NeuralNet:", grid_mlp.best_params_)


# ===============================
# 8. SELECCIÓN DEL MEJOR MODELO
# ===============================
comparison_df = pd.concat([
    results_base_df.assign(Tipo="Base"),
    results_opt_df.assign(Tipo="Optimizado")
], ignore_index=True)

comparison_df = comparison_df.sort_values(["AUC_val", "F1_val"], ascending=False)
print("\nComparación final:")
print(comparison_df)

best_row = comparison_df.iloc[0]
best_model_name = best_row["Modelo"]
print("\nMejor modelo según AUC/F1 en validación:", best_model_name)

if "ElasticNet" in best_model_name:
    final_model = optimized_models["ElasticNet_Logistic"]
elif "RandomForest" in best_model_name:
    final_model = optimized_models["RandomForest"]
elif "XGBoost" in best_model_name:
    final_model = optimized_models["XGBoost"]
else:
    final_model = optimized_models["NeuralNet"]


# ===============================
# 9. VALIDACIÓN CRUZADA DEL MODELO FINAL
# ===============================
final_cv_auc = cross_val_score(
    final_model,
    X,
    y,
    cv=cv_strategy,
    scoring="roc_auc",
    n_jobs=-1
)

cv_results_df = pd.DataFrame({
    "Fold": np.arange(1, len(final_cv_auc) + 1),
    "AUC_CV": final_cv_auc
})
print("\nAUC Validación Cruzada:")
print(cv_results_df)
print("AUC promedio CV:", final_cv_auc.mean())
print("Desviación estándar CV:", final_cv_auc.std())


# ===============================
# 10. MATRIZ DE CONFUSIÓN, ROC Y REPORTE
# ===============================
final_model.fit(X_train, y_train)

pred_val = final_model.predict(X_val)
prob_val = final_model.predict_proba(X_val)[:, 1]

# Matriz de confusión
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_val, pred_val, ax=ax)
plt.title("Matriz de confusión - Modelo final")
plt.tight_layout()
plt.savefig(output_dir / "matriz_confusion_modelo_final.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

# Curva ROC
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_val, prob_val, ax=ax)
plt.title("Curva ROC - Modelo final")
plt.tight_layout()
plt.savefig(output_dir / "curva_roc_modelo_final.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

# Gráfico comparativo de AUC y F1 en validación
plot_df = comparison_df[["Modelo", "AUC_val", "F1_val"]].copy()
plot_df = plot_df.sort_values("AUC_val", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(plot_df))
width = 0.35

ax.barh(x - width/2, plot_df["AUC_val"], height=width, label="AUC_val")
ax.barh(x + width/2, plot_df["F1_val"], height=width, label="F1_val")
ax.set_yticks(x)
ax.set_yticklabels(plot_df["Modelo"])
ax.set_xlabel("Puntaje")
ax.set_title("Comparación de modelos en validación")
ax.legend()
plt.tight_layout()
plt.savefig(output_dir / "comparacion_modelos_auc_f1.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

# Reporte de clasificación
classification_rep = classification_report(y_val, pred_val, output_dict=True)
classification_rep_df = pd.DataFrame(classification_rep).transpose()
print("\nReporte de clasificación:")
print(classification_rep_df)


# ===============================
# 11. IMPORTANCIA DE VARIABLES
# ===============================
feature_names = get_feature_names_from_pipeline(final_model, numeric_features, categorical_features)
classifier = final_model.named_steps["classifier"]

feature_importance_df = None

if hasattr(classifier, "feature_importances_"):
    feature_importance_df = pd.DataFrame({
        "Variable": feature_names,
        "Importancia": classifier.feature_importances_
    }).sort_values("Importancia", ascending=False)
    importance_title = "Importancia de variables - Modelo final"

elif hasattr(classifier, "coef_"):
    feature_importance_df = pd.DataFrame({
        "Variable": feature_names,
        "Importancia": np.abs(classifier.coef_[0]),
        "Coeficiente": classifier.coef_[0]
    }).sort_values("Importancia", ascending=False)
    importance_title = "Magnitud de coeficientes - Modelo final"

else:
    perm = permutation_importance(
        final_model,
        X_val,
        y_val,
        n_repeats=15,
        random_state=42,
        n_jobs=-1,
        scoring="roc_auc"
    )
    feature_importance_df = pd.DataFrame({
        "Variable": features,
        "Importancia": perm.importances_mean
    }).sort_values("Importancia", ascending=False)
    importance_title = "Permutation importance - Modelo final"

print("\nTop 10 variables más importantes:")
print(feature_importance_df.head(10))

fig, ax = plt.subplots(figsize=(9, 6))
plot_imp = feature_importance_df.head(10).sort_values("Importancia", ascending=True)
ax.barh(plot_imp["Variable"], plot_imp["Importancia"])
ax.set_title(importance_title)
ax.set_xlabel("Importancia")
plt.tight_layout()
plt.savefig(output_dir / "importancia_variables_top10.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)


# ===============================
# 12. EXPORTACIÓN DE RESULTADOS
# ===============================
results_base_df.to_csv(output_dir / "resultados_modelos_base.csv", index=False)
results_opt_df.to_csv(output_dir / "resultados_modelos_optimizados.csv", index=False)
comparison_df.to_csv(output_dir / "comparacion_final_modelos.csv", index=False)
cv_results_df.to_csv(output_dir / "validacion_cruzada_modelo_final.csv", index=False)
classification_rep_df.to_csv(output_dir / "classification_report_modelo_final.csv", index=True)
feature_importance_df.to_csv(output_dir / "importancia_variables_modelo_final.csv", index=False)

summary_lines = [
    "RESUMEN EJECUTIVO - TITANIC ML",
    f"Mejor modelo: {best_model_name}",
    f"AUC validación: {best_row['AUC_val']:.4f}",
    f"F1 validación: {best_row['F1_val']:.4f}",
    f"KS validación: {best_row['KS_val']:.4f}",
    f"AUC CV promedio: {final_cv_auc.mean():.4f}",
    f"AUC CV desviación estándar: {final_cv_auc.std():.4f}",
]

with open(output_dir / "resumen_ejecutivo.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

print("\nArchivos exportados en:", output_dir.resolve())
for file in sorted(output_dir.iterdir()):
    print("-", file.name)
