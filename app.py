from flask import Flask, request, jsonify, send_from_directory
import pandas as pd, os, joblib, numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- 🔧 Auto-detect dataset path ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "AirQuality_cleaned.csv")

app = Flask(__name__)

def build_aqi_proxy(df, pollutant_cols):
    mins = df[pollutant_cols].min()
    maxs = df[pollutant_cols].max()
    ranges = (maxs - mins).replace(0, 1)
    scaled = (df[pollutant_cols] - mins) / ranges
    df['AQI_PROXY'] = scaled.mean(axis=1) * 500
    df['AQI_PROXY'] = df['AQI_PROXY'].clip(0, 500)
    return df

def prepare_models():
    df = pd.read_csv(DATA_PATH)

    possible = ['CO(GT)', 'NMHC(GT)', 'C6H6(GT)', 'NOx(GT)', 'NO2(GT)', 'T', 'RH', 'AH']
    features = [c for c in possible if c in df.columns]
    pollutant_cols = [c for c in features if c not in ['T', 'RH', 'AH']]

    df = build_aqi_proxy(df, pollutant_cols)
    df['AQ_CAT'] = df['AQI_PROXY'].apply(lambda x: 'Good' if x <= 50 else ('Moderate' if x <= 100 else 'Unhealthy'))
    df['AQ_CAT_NUM'] = df['AQ_CAT'].map({'Good': 0, 'Moderate': 1, 'Unhealthy': 2})

    X = df[features]
    y_reg = df['AQI_PROXY']
    y_clf = df['AQ_CAT_NUM']

    imputer = SimpleImputer(strategy='median')
    X = pd.DataFrame(imputer.fit_transform(X), columns=features)

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    lr = LinearRegression().fit(X_train, y_reg_train)
    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_reg_train)
    scaler = StandardScaler().fit(X_train)
    svr = SVR(C=1.0, kernel='rbf', epsilon=5.0).fit(scaler.transform(X_train), y_reg_train)
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_clf_train)
    svc = SVC(C=1.0, kernel='rbf', probability=True).fit(scaler.transform(X_train), y_clf_train)

    os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    joblib.dump(lr, os.path.join(BASE_DIR, 'models', 'linear_regressor.pkl'))
    joblib.dump(rf_reg, os.path.join(BASE_DIR, 'models', 'rf_regressor.pkl'))
    joblib.dump(svr, os.path.join(BASE_DIR, 'models', 'svr_regressor.pkl'))
    joblib.dump(rf_clf, os.path.join(BASE_DIR, 'models', 'rf_classifier.pkl'))
    joblib.dump(svc, os.path.join(BASE_DIR, 'models', 'svc_classifier.pkl'))
    joblib.dump(imputer, os.path.join(BASE_DIR, 'models', 'imputer.pkl'))
    joblib.dump(features, os.path.join(BASE_DIR, 'models', 'features.pkl'))
    joblib.dump(scaler, os.path.join(BASE_DIR, 'models', 'scaler.pkl'))

    return features

# --- Prepare models at startup ---
FEATURES = prepare_models()

@app.route('/')
def home():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/script.js')
def script_js():
    return send_from_directory(BASE_DIR, 'script.js')

@app.route('/favicon.ico')
def favicon():
    # Optional: serve a real icon if available; otherwise return 204
    return ('', 204)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data:
        return jsonify({"error": "Please send JSON body with feature values."}), 400

    base_models = os.path.join(BASE_DIR, 'models')
    lr = joblib.load(os.path.join(base_models, 'linear_regressor.pkl'))
    rf_reg = joblib.load(os.path.join(base_models, 'rf_regressor.pkl'))
    svr = joblib.load(os.path.join(base_models, 'svr_regressor.pkl'))
    rf_clf = joblib.load(os.path.join(base_models, 'rf_classifier.pkl'))
    svc = joblib.load(os.path.join(base_models, 'svc_classifier.pkl'))
    imputer = joblib.load(os.path.join(base_models, 'imputer.pkl'))
    features = joblib.load(os.path.join(base_models, 'features.pkl'))
    scaler = joblib.load(os.path.join(base_models, 'scaler.pkl'))

    row = [data.get(f, None) for f in features]
    arr = np.array(row, dtype=float).reshape(1, -1)
    arr = imputer.transform(arr)

    lr_pred = float(lr.predict(arr)[0])
    rf_pred = float(rf_reg.predict(arr)[0])
    svr_pred = float(svr.predict(scaler.transform(arr))[0])

    rf_clf_pred = int(rf_clf.predict(arr)[0])
    svc_pred = int(svc.predict(scaler.transform(arr))[0])

    num2cat = {0: 'Good', 1: 'Moderate', 2: 'Unhealthy'}

    return jsonify({
        "predictions": {
            "linear_regression_aqi": lr_pred,
            "random_forest_aqi": rf_pred,
            "svr_aqi": svr_pred
        },
        "classification": {
            "rf_class_num": rf_clf_pred,
            "rf_class": num2cat[rf_clf_pred],
            "svc_class_num": svc_pred,
            "svc_class": num2cat[svc_pred]
        }
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
