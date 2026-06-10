import os
import warnings
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template
from sklearn.exceptions import InconsistentVersionWarning

# Suppress serialization and version mismatch alerts
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

app = Flask(__name__)

MODEL_PATH = 'loan_risk_model.pkl'
SCALER_PATH = 'scaler.pkl'

model = None
scaler = None

def load_artifacts():
    global model, scaler
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            print("Artifacts loaded successfully.")
        except Exception as e:
            print(f"Error loading pickle artifacts: {str(e)}")
    else:
        print("Artifact file missing in the root directory.")

load_artifacts()

def get_age_group(age):
    if age <= 25: return '20-25'
    elif age <= 30: return '26-30'
    elif age <= 35: return '31-35'
    elif age <= 40: return '36-40'
    elif age <= 45: return '41-45'
    elif age <= 50: return '46-50'
    elif age <= 55: return '51-55'
    elif age <= 60: return '56-60'
    elif age <= 65: return '61-65'
    elif age <= 70: return '66-70'
    elif age <= 75: return '71-75'
    else: return '76+'

def preprocess_inputs(data):
    """
    Builds and orders the data array to match the structural inputs 
    expected by the trained XGBoost model.
    """
    income = float(data.get('Income'))
    experience = int(data.get('Experience'))
    current_job_yrs = int(data.get('CURRENT_JOB_YRS'))
    current_house_yrs = int(data.get('CURRENT_HOUSE_YRS'))
    age = int(data.get('Age'))
    
    age_group_str = get_age_group(age)
    married_single_encoded = 1 if data.get('Married/Single').lower() == 'single' else 0
    
    age_group_map = {
        '20-25': 0, '26-30': 1, '31-35': 2, '36-40': 3, '41-45': 4,
        '46-50': 5, '51-55': 6, '56-60': 7, '61-65': 8, '66-70': 9,
        '71-75': 10, '76+': 11
    }
    age_group_encoded = age_group_map.get(age_group_str, 0)
    
    house_ownership = data.get('House_Ownership')
    car_ownership = data.get('Car_Ownership')
    zone = data.get('Zone')
    profession_category = data.get('Profession_Category')
    
    # 1. Map all fields out explicitly
    encoded_features = {
        'Income': income,
        'Experience': experience,
        'Married/Single': married_single_encoded,
        'CURRENT_JOB_YRS': current_job_yrs,
        'CURRENT_HOUSE_YRS': current_house_yrs,
        'Age_Group': age_group_encoded,
        
        'House_Ownership_owned': 1 if house_ownership == 'owned' else 0,
        'House_Ownership_rented': 1 if house_ownership == 'rented' else 0,
        
        'Car_Ownership_yes': 1 if car_ownership == 'yes' else 0,
        
        # Zone_East and Zone_Central act as baseline indicators (0 across all below)
        'Zone_North': 1 if zone == 'North' else 0,
        'Zone_South': 1 if zone == 'South' else 0,
        'Zone_West': 1 if zone == 'West' else 0,
        
        # Complete selection array required by model
        'Profession_Category_Artist': 1 if profession_category == 'Artist' else 0,
        'Profession_Category_Aviation': 1 if profession_category == 'Aviation' else 0,
        'Profession_Category_Doctor': 1 if profession_category == 'Doctor' else 0,
        'Profession_Category_Engineer': 1 if profession_category == 'Engineer' else 0,
        'Profession_Category_Finance': 1 if profession_category == 'Finance' else 0,
        'Profession_Category_Government': 1 if profession_category == 'Government' else 0,
        'Profession_Category_Hospitality': 1 if profession_category == 'Hospitality' else 0,
        'Profession_Category_IT_Professional': 1 if profession_category == 'IT_Professional' else 0,
        'Profession_Category_Media_Writing': 1 if profession_category == 'Media_Writing' else 0,
        'Profession_Category_Scientist': 1 if profession_category == 'Scientist' else 0,
        'Profession_Category_Support': 1 if profession_category == 'Support' else 0
    }
    
    df_instance = pd.DataFrame([encoded_features])
    
    # 2. Scale the numerical columns 
    numeric_cols = ['Income', 'Experience', 'CURRENT_JOB_YRS', 'CURRENT_HOUSE_YRS']
    df_instance[numeric_cols] = scaler.transform(df_instance[numeric_cols])
    
    # 3. Force exact structural order layout required by your model
    expected_columns = [
        'Income', 'Experience', 'Married/Single', 'CURRENT_JOB_YRS', 'CURRENT_HOUSE_YRS', 'Age_Group',
        'House_Ownership_owned', 'House_Ownership_rented', 'Car_Ownership_yes',
        'Zone_North', 'Zone_South', 'Zone_West',
        'Profession_Category_Artist', 'Profession_Category_Aviation', 'Profession_Category_Doctor', 'Profession_Category_Engineer',
        'Profession_Category_Finance', 'Profession_Category_Government', 'Profession_Category_Hospitality', 'Profession_Category_IT_Professional',
        'Profession_Category_Media_Writing', 'Profession_Category_Scientist', 'Profession_Category_Support'
    ]
    
    df_instance = df_instance[expected_columns]
    return df_instance

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'success': False, 'message': 'Prediction artifacts missing.'}), 500
        
    try:
        data = request.get_json()
        processed_df = preprocess_inputs(data)
        
        prob_high_risk = float(model.predict_proba(processed_df)[0][1])
        prediction_class = int(model.predict(processed_df)[0])
        
        return jsonify({
            'success': True,
            'prediction': prediction_class,
            'risk_label': "High Risk" if prediction_class == 1 else "Low Risk",
            'risk_badge': "danger" if prediction_class == 1 else "success",
            'probability': round(prob_high_risk * 100, 2),
            'message': 'Success'
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'Internal Pipeline Error: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)