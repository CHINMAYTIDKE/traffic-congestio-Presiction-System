import joblib
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class TrafficPredictor:
    def __init__(self, model_path='models/traffic_model.pkl'):
        self.model_path = model_path
        self.model = None
        self.encoders = {}
        self.scaler = None
        self.trained = False
        
        self.load_model()
        
    def load_model(self):
        if os.path.exists(self.model_path):
            artifacts = joblib.load(self.model_path)
            self.model = artifacts['model']
            self.encoders = artifacts.get('encoders', {})
            self.scaler = artifacts.get('scaler')
            self.trained = True
            
    def get_dataset_stats(self, filepath):
        """Calculates insights from the dataset for dashboard rendering"""
        df = pd.read_csv(filepath)
        
        # Fill missing string/number for json safety
        df.replace({np.nan: None}, inplace=True)
        
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        missing = df.isnull().sum().to_dict()
        
        # Re-load numeric strictly to compute describe without None
        df_num = pd.read_csv(filepath, usecols=num_cols)
        summary_stats = df_num.describe().to_dict()
        
        # Pearson correlation
        corr_matrix = df_num.corr().fillna(0).to_dict()
        
        # Extract distributions
        distributions = {}
        for col in df.columns:
            if col in cat_cols:
                distributions[col] = df[col].value_counts().to_dict()
            else:
                # Group numeric into 5 bins
                try:
                    s = df_num[col].dropna()
                    if len(s) > 0:
                        counts, bins = np.histogram(s, bins=5)
                        dist = {f"{bins[i]:.1f}-{bins[i+1]:.1f}": int(counts[i]) for i in range(len(counts))}
                        distributions[col] = dist
                except:
                    distributions[col] = {}
                
        return {
            'num_rows': int(df.shape[0]),
            'num_cols': int(df.shape[1]),
            'columns': list(df.columns),
            'numeric_features': num_cols,
            'categorical_features': cat_cols,
            'missing_values': missing,
            'summary_stats': summary_stats,
            'correlation': corr_matrix,
            'distributions': distributions,
            'head': df.head(10).to_dict(orient='records')
        }

    def train_on_dataset(self, filepath):
        """Trains the ML model directly from the uploaded dataset"""
        df = pd.read_csv(filepath)
        
        # Standardize target assumption (last col or congestion_level)
        target_col = 'congestion_level'
        if target_col not in df.columns:
            target_col = df.columns[-1]
            
        df = df.dropna(subset=[target_col])
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        num_cols = X.select_dtypes(include=[np.number]).columns
        cat_cols = X.select_dtypes(exclude=[np.number]).columns
        
        # Handle Missing
        X[num_cols] = X[num_cols].fillna(X[num_cols].mean())
        for col in cat_cols:
            if not X[col].mode().empty:
                X[col] = X[col].fillna(X[col].mode()[0])
            
        # Feature Encoding
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
            
        # Scaling
        scaler = StandardScaler()
        if len(num_cols) > 0:
            X[num_cols] = scaler.fit_transform(X[num_cols])
        
        # Train / Test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Random Forest specific
        model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
        model.fit(X_train, y_train)
        
        # Metrics setup
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        try:
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        except:
            prec, rec, f1 = 0, 0, 0
            
        conf_mat = confusion_matrix(y_test, y_pred).tolist()
        
        importance = model.feature_importances_.tolist()
        feature_importance = dict(zip(X.columns, importance))
        
        # Save output
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        artifacts = {
            'model': model,
            'encoders': encoders,
            'scaler': scaler,
            'expected_features': list(X.columns),
            'num_cols': list(num_cols),
            'cat_cols': list(cat_cols)
        }
        joblib.dump(artifacts, self.model_path)
        self.load_model()
        
        return {
            'accuracy': acc, 'precision': prec, 'recall': rec, 'f1_score': f1,
            'confusion_matrix': conf_mat,
            'feature_importance': feature_importance,
            'train_size': len(X_train), 'test_size': len(X_test),
            'classes': list(np.unique(y_test))
        }

    def predict(self, input_data):
        if not self.trained:
            raise Exception("Model not trained.")
            
        artifacts = joblib.load(self.model_path)
        expected_features = artifacts.get('expected_features', [])
        num_cols = artifacts.get('num_cols', [])
        cat_cols = artifacts.get('cat_cols', [])
        
        df = pd.DataFrame([input_data])
        
        # Inject defaults for missing inputs
        for col in expected_features:
            if col not in df.columns:
                df[col] = 0
                
        df = df[expected_features]
        
        # Encode cat values safely
        for col in cat_cols:
            le = self.encoders.get(col)
            if le:
                df[col] = df[col].astype(str).map(
                    lambda s: s if s in le.classes_ else le.classes_[0]
                )
                df[col] = le.transform(df[col])
                
        if len(num_cols) > 0:
            df[num_cols] = self.scaler.transform(df[num_cols])
            
        prediction = self.model.predict(df)[0]
        
        try:
            probabilities = self.model.predict_proba(df)[0]
            classes = self.model.classes_
            prob_dict = {classes[i]: float(probabilities[i]) for i in range(len(classes))}
        except:
            prob_dict = {prediction: 1.0}
            
        return prediction, prob_dict
