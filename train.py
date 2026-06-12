import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import optuna

# -------------------------------
# Evaluation Function
# -------------------------------
def evaluate_model(name, y_test, y_pred, y_prob):
    print(f"\n{name} Performance")
    print("-" * 30)
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1 Score :", f1_score(y_test, y_pred))
    print("ROC-AUC  :", roc_auc_score(y_test, y_prob))

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("data/heart_disease_cleaned.csv")
df['target'] = (df['num'] > 0).astype(int)
df = df.drop(columns=["id", "dataset", "num"])

categorical_cols = df.select_dtypes(include=['object', 'bool']).columns.tolist()
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'target' in numeric_cols:
    numeric_cols.remove('target')

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -------------------------------
# 1️⃣ CatBoost + Optuna
# -------------------------------
def objective(trial):
    params = {
        "iterations": trial.suggest_int("iterations", 1000, 3000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
        "depth": trial.suggest_int("depth", 4, 12),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "random_strength": trial.suggest_float("random_strength", 0.0, 1.0),
        "border_count": trial.suggest_int("border_count", 32, 255),
        "verbose": 0,
        "eval_metric": "AUC",
        "random_state": 42
    }

    model = CatBoostClassifier(**params)
    train_pool = Pool(X_train, y_train, cat_features=categorical_cols)
    valid_pool = Pool(X_test, y_test, cat_features=categorical_cols)
    
    model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=50)
    
    preds = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)
    return auc

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)  # You can increase n_trials for better results

best_params = study.best_params
print("\nBest CatBoost Hyperparameters:", best_params)

# Train final model with best parameters
cat_model = CatBoostClassifier(**best_params, eval_metric='AUC', random_state=42, verbose=100)
cat_model.fit(Pool(X_train, y_train, cat_features=categorical_cols),
              eval_set=Pool(X_test, y_test, cat_features=categorical_cols),
              early_stopping_rounds=50)

cat_pred = cat_model.predict(X_test)
cat_prob = cat_model.predict_proba(X_test)[:, 1]
evaluate_model("CatBoost (Optuna Optimized)", y_test, cat_pred, cat_prob)

# -------------------------------
# 2️⃣ Random Forest (for comparison)
# -------------------------------
X_train_rf = pd.get_dummies(X_train, columns=categorical_cols)
X_test_rf = pd.get_dummies(X_test, columns=categorical_cols)
X_test_rf = X_test_rf.reindex(columns=X_train_rf.columns, fill_value=0)

rf_model = RandomForestClassifier(n_estimators=500, class_weight='balanced', random_state=42)
rf_model.fit(X_train_rf, y_train)
rf_pred = rf_model.predict(X_test_rf)
rf_prob = rf_model.predict_proba(X_test_rf)[:, 1]
evaluate_model("Random Forest", y_test, rf_pred, rf_prob)

# -------------------------------
# 3️⃣ SVM
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled = scaler.transform(X_test[numeric_cols])

svm_model = SVC(probability=True, class_weight='balanced', random_state=42)
svm_model.fit(X_train_scaled, y_train)
svm_pred = svm_model.predict(X_test_scaled)
svm_prob = svm_model.predict_proba(X_test_scaled)[:, 1]
evaluate_model("SVM", y_test, svm_pred, svm_prob)

# -------------------------------
# Save Models
# -------------------------------
joblib.dump(cat_model, "catboost_model.pkl")
joblib.dump(rf_model, "random_forest_model.pkl")
joblib.dump(svm_model, "svm_model.pkl")
print("\nAll models saved successfully!")