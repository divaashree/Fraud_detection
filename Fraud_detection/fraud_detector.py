import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

class FraudDetector:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=25,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            class_weight={0: 1, 1: 10}
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = []
    
    def create_strong_fraud_dataset(self):
        """Create dataset with clear fraud patterns"""
        print("🔄 Creating dataset with strong fraud patterns...")
        np.random.seed(42)
        n_samples = 100000
        
        data = {
            'transaction_id': range(n_samples),
            'amount': np.zeros(n_samples),
            'merchant_risk': np.zeros(n_samples),
            'customer_history': np.zeros(n_samples),
            'transaction_hour': np.zeros(n_samples),
            'is_weekend': np.zeros(n_samples),
            'is_night': np.zeros(n_samples),
            'is_fraud': np.zeros(n_samples)
        }
        
        for i in range(n_samples):
            if np.random.random() < 0.03:
                data['amount'][i] = np.random.exponential(800) + 300
                data['merchant_risk'][i] = np.random.choice([4, 5], p=[0.3, 0.7])
                data['customer_history'][i] = np.random.randint(1, 15)
                data['transaction_hour'][i] = np.random.choice([0, 1, 2, 3, 4, 22, 23])
                data['is_weekend'][i] = np.random.choice([0, 1], p=[0.3, 0.7])
                data['is_night'][i] = 1
                data['is_fraud'][i] = 1
            else:
                data['amount'][i] = np.random.exponential(50) + 10
                data['merchant_risk'][i] = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
                data['customer_history'][i] = np.random.randint(30, 730)
                data['transaction_hour'][i] = np.random.randint(8, 20)
                data['is_weekend'][i] = np.random.choice([0, 1], p=[0.8, 0.2])
                data['is_night'][i] = 0
                data['is_fraud'][i] = 0
        
        df = pd.DataFrame(data)
        
        df['amount_to_history_ratio'] = df['amount'] / (df['customer_history'] + 1)
        df['high_risk_merchant'] = (df['merchant_risk'] >= 4).astype(int)
        df['new_customer'] = (df['customer_history'] < 30).astype(int)
        df['suspicious_time'] = ((df['is_night'] == 1) | (df['is_weekend'] == 1)).astype(int)
        df['risk_score'] = (df['high_risk_merchant'] + df['new_customer'] + df['suspicious_time'])
        
        fraud_count = df['is_fraud'].sum()
        print(f"✅ Created dataset with {fraud_count} fraud cases ({fraud_count/len(df)*100:.2f}%)")
        
        return df
    
    def prepare_features(self, df):
        """Prepare features for training"""
        available_features = [
            'amount', 'merchant_risk', 'customer_history', 'transaction_hour',
            'is_weekend', 'is_night', 'amount_to_history_ratio', 
            'high_risk_merchant', 'new_customer', 'suspicious_time', 'risk_score'
        ]
        
        self.feature_names = available_features
        print(f"✅ Using {len(available_features)} features")
        return df[available_features]
    
    def train(self):
        """Train the fraud detection model"""
        try:
            print("🚀 Creating training dataset...")
            df = self.create_strong_fraud_dataset()
            
            X = self.prepare_features(df)
            y = df['is_fraud']
            
            print(f"🔧 Features: {X.shape[1]}, Samples: {X.shape[0]}")
            print(f"🎯 Fraud rate: {y.mean():.4f} ({y.sum()} fraud cases)")
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            print("🤖 Training model...")
            self.model.fit(X_train_scaled, y_train)
            self.is_trained = True
            
            train_score = self.model.score(X_train_scaled, y_train)
            test_score = self.model.score(X_test_scaled, y_test)
            
            y_pred = self.model.predict(X_test_scaled)
            fraud_detected = y_pred[y_test == 1].sum()
            total_fraud = y_test.sum()
            
            print(f"✅ Model trained successfully!")
            print(f"📊 Train accuracy: {train_score:.4f}")
            print(f"📊 Test accuracy: {test_score:.4f}")
            print(f"🎯 Fraud detection rate: {fraud_detected}/{total_fraud} ({fraud_detected/total_fraud*100:.1f}%)")
            
            return True
            
        except Exception as e:
            print(f"❌ Error training model: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def save_model(self, filepath):
        """Save trained model and scaler"""
        if self.is_trained:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }
            joblib.dump(model_data, filepath)
            print(f"💾 Model saved to {filepath}")
            return True
        return False

if __name__ == "__main__":
    detector = FraudDetector()
    model_path = r"C:\DIVAKAR\Data Mining\Fraud_detection\trained_model.pkl"
    
    success = detector.train()
    
    if success:
        detector.save_model(model_path)
        print("\n🎉 Model trained and saved successfully!")
        print("🚀 Now run: streamlit run app.py")
    else:
        print("💥 Model training failed!")