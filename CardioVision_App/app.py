from flask import Flask, render_template, request
import pandas as pd, joblib, numpy as np, os

app = Flask(__name__)

MODEL_DIR = "model"
preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
rfe = joblib.load(os.path.join(MODEL_DIR, "rfe_selector.joblib"))
model = joblib.load(os.path.join(MODEL_DIR, "stacking_model.joblib"))

DATA_PATH = "Cardiovascular_Disease_Dataset.csv"
df = pd.read_csv(DATA_PATH)
form_cols = [c for c in df.columns if c not in ('patientid','target')]

@app.route('/')
def index():
    medians = df.median(numeric_only=True).to_dict()
    return render_template('index.html', columns=form_cols, medians=medians)

def generate_prescription(pred):
    if pred == 0:
        msg = '💖 Low risk / No heart disease predicted. Maintain a balanced diet and exercise regularly.'
    else:
        msg = '⚠️ High risk of heart disease predicted — consult a doctor and follow heart-healthy habits.'
    return msg

@app.route('/predict', methods=['POST'])
def predict():
    user_vals = {}
    for c in form_cols:
        raw = request.form.get(c)
        if raw == '': raw = df[c].median()
        try:
            val = float(raw)
        except:
            val = raw
        user_vals[c] = val
    user_df = pd.DataFrame([user_vals])
    user_trans = preprocessor.transform(user_df)
    user_sel = rfe.transform(user_trans)
    pred = model.predict(user_sel)[0]
    prescription = generate_prescription(int(pred))
    return render_template('result.html', prediction=int(pred), prescription=prescription)

if __name__ == '__main__':
    app.run(debug=True)
