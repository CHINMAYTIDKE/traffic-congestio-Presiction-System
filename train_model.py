import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os
import random

def generate_synthetic_data(num_samples=1000):
    """
    Generates a synthetic dataset for traffic congestion prediction
    if a real dataset is not available.
    """
    print("Generating synthetic dataset...")
    data = []
    weather_conds = ['Clear', 'Rainy', 'Snowy', 'Foggy']
    road_types = ['Highway', 'City Center', 'Suburb']
    
    for _ in range(num_samples):
        hour = random.randint(0, 23)
        day_of_week = random.randint(0, 6) # 0=Monday, 6=Sunday
        is_weekend = 1 if day_of_week >= 5 else 0
        weather = random.choice(weather_conds)
        road_type = random.choice(road_types)
        
        # Logic to simulate realistic conditions
        # Higher volume during rush hours (8-10, 17-19)
        if (8 <= hour <= 10) or (17 <= hour <= 19):
            vehicle_count = random.randint(200, 500)
            avg_speed = random.randint(10, 40)
        else:
            vehicle_count = random.randint(30, 200)
            avg_speed = random.randint(40, 90)
            
        # Adjust based on weather
        if weather in ['Snowy', 'Foggy']:
            avg_speed = max(5, avg_speed - 15)
            
        # Determine congestion level
        # A simple heuristic to assign a target variable logically
        metric = vehicle_count / (avg_speed + 1)
        if metric < 2:
            congestion = 'Low'
        elif metric < 5:
            congestion = 'Medium'
        elif metric < 10:
            congestion = 'High'
        else:
            congestion = 'Severe'
            
        data.append([hour, day_of_week, weather, vehicle_count, avg_speed, is_weekend, road_type, congestion])
        
    df = pd.DataFrame(data, columns=['hour_of_day', 'day_of_week', 'weather_condition', 
                                     'vehicle_count', 'average_speed', 'is_weekend', 
                                     'road_type', 'congestion_level'])
    df.to_csv('dataset.csv', index=False)
    print("dataset.csv created successfully.")

def train_model():
    """
    Trains the Random Forest model on the dataset and saves model + preprocessing objects.
    """
    if not os.path.exists('dataset.csv'):
        generate_synthetic_data()
        
    print("Loading dataset...")
    df = pd.read_csv('dataset.csv')
    
    print("Cleaning and preprocessing data...")
    # Separate features and target
    X = df.drop('congestion_level', axis=1)
    y = df['congestion_level']
    
    # Encode categorical features
    encoders = {}
    for col in ['weather_condition', 'road_type']:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
        
    # Standardize numerical features
    scaler = StandardScaler()
    X[['vehicle_count', 'average_speed']] = scaler.fit_transform(X[['vehicle_count', 'average_speed']])
    
    # Split the dataset
    print("Splitting dataset into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train model
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model
    accuracy = model.score(X_test, y_test)
    print(f"Model Accuracy on Test Set: {accuracy * 100:.2f}%")
    
    # Save the model and preprocessing objects
    print("Saving the trained model and preprocessors...")
    artifacts = {
        'model': model,
        'encoders': encoders,
        'scaler': scaler
    }
    joblib.dump(artifacts, 'model_artifacts.joblib')
    print("Training complete! Artifacts saved to model_artifacts.joblib")

if __name__ == "__main__":
    train_model()
