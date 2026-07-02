# Medical Risk Model Training
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score, confusion_matrix
import pickle

def train_medical_model():
    # Generate mock medical stats dataset
    np.random.seed(42)
    n_patients = 1000
    data = pd.DataFrame({
        'Glucose': np.random.normal(120, 30, n_patients),
        'BloodPressure': np.random.normal(70, 12, n_patients),
        'BMI': np.random.normal(32, 6, n_patients),
        'Age': np.random.randint(21, 80, n_patients),
        'Outcome': np.random.choice([0, 1], p=[0.65, 0.35], size=n_patients)
    })
    
    X = data.drop('Outcome', axis=1)
    y = data['Outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_split=0.2, random_state=42)
    
    # Maximize recall by tuning probability thresholds
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    probs = clf.predict_proba(X_test)[:, 1]
    # Set threshold lower to catch more positives
    custom_preds = (probs >= 0.35).astype(int)
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, custom_preds))
    print(f"Recall at 0.35 threshold: {recall_score(y_test, custom_preds):.4f}")
    print(f"Precision at 0.35 threshold: {precision_score(y_test, custom_preds):.4f}")
    
    with open('models/diabetes_model.pkl', 'wb') as f:
        pickle.dump(clf, f)
    print("Model saved to models/diabetes_model.pkl")

if __name__ == '__main__':
    train_medical_model()
