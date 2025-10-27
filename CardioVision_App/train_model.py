import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import StackingClassifier
from imblearn.over_sampling import SMOTE

DATA_PATH = "Cardiovascular_Disease_Dataset.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
target = 'target' if 'target' in df.columns else df.columns[-1]
if 'patientid' in df.columns:
    df = df.drop(columns=['patientid'])
X = df.drop(columns=[target])
y = df[target].astype(int)

cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()
num_cols = X.select_dtypes(include=['int64','float64','int32','float32']).columns.tolist()

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), cat_cols)
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train_trans = preprocessor.fit_transform(X_train)
X_test_trans = preprocessor.transform(X_test)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_trans, y_train)

rfe_estimator = LogisticRegression(max_iter=2000)
rfe = RFE(rfe_estimator, n_features_to_select=min(12, X_train_bal.shape[1]))
rfe.fit(X_train_bal, y_train_bal)

X_train_sel = rfe.transform(X_train_bal)
X_test_sel = rfe.transform(X_test_trans)

xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
lgb = LGBMClassifier(random_state=42)
meta_lr = LogisticRegression(max_iter=2000)

stack_model = StackingClassifier(estimators=[('xgb', xgb), ('lgb', lgb)], final_estimator=meta_lr)
stack_model.fit(X_train_sel, y_train_bal)

y_pred = stack_model.predict(X_test_sel)
print('Accuracy:', accuracy_score(y_test, y_pred))
print('F1 Score:', f1_score(y_test, y_pred))

joblib.dump(preprocessor, os.path.join(MODEL_DIR, 'preprocessor.joblib'))
joblib.dump(rfe, os.path.join(MODEL_DIR, 'rfe_selector.joblib'))
joblib.dump(stack_model, os.path.join(MODEL_DIR, 'stacking_model.joblib'))
print('Model and artifacts saved successfully.')
