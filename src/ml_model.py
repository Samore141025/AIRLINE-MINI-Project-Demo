import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
import joblib
import os

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

class AirlineDelayPredictor:
    def __init__(self, data_path='data/flights.csv'):
        self.data_path = data_path
        self.best_model = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_and_preprocess(self):
        df = pd.read_csv(self.data_path)
        
        # Drop cancelled flights for delay prediction
        df = df[df['Cancelled'] == 0]
        
        # Features mentioned in PRD
        features = ['Airline', 'Origin', 'Destination', 'Hour', 'Day_of_Week', 'Month']
        target = 'Is_Delayed'
        
        X = df[features].copy()
        y = df[target]
        
        # Encoding categorical variables
        categorical_cols = ['Airline', 'Origin', 'Destination', 'Day_of_Week', 'Month']
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
            
        return train_test_split(X, y, test_size=0.2, random_state=42)

    def train_models(self):
        X_train, X_test, y_train, y_test = self.load_and_preprocess()
        
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        }
        
        if XGB_AVAILABLE:
            models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        else:
            print("Warning: XGBoost not found. Skipping XGBoost training. (Targeted accuracy might be slightly lower)")
        
        results = {}
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'auc': roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            }
            print(f"{name} Accuracy: {results[name]['accuracy']:.4f}")
            
        # Select best model based on F1-score
        self.best_model_name = max(results, key=lambda x: results[x]['f1'])
        self.best_model = models[self.best_model_name]
        print(f"\nBest Model: {self.best_model_name}")
        
        # Save model and artifacts
        if not os.path.exists('models'):
            os.makedirs('models')
            
        joblib.dump(self.best_model, 'models/delay_predictor_model.pkl')
        joblib.dump(self.label_encoders, 'models/label_encoders.pkl')
        
        return results

    def predict(self, input_data):
        # input_data: dict with keys ['Airline', 'Origin', 'Destination', 'Hour', 'Day_of_Week', 'Month']
        if self.best_model is None:
            self.best_model = joblib.load('models/delay_predictor_model.pkl')
            self.label_encoders = joblib.load('models/label_encoders.pkl')
            
        df_input = pd.DataFrame([input_data])
        for col, le in self.label_encoders.items():
            df_input[col] = le.transform(df_input[col])
            
        prediction = self.best_model.predict(df_input)[0]
        probability = self.best_model.predict_proba(df_input)[0][1]
        
        return prediction, probability

if __name__ == "__main__":
    predictor = AirlineDelayPredictor()
    predictor.train_models()
