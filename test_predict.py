from ml import TrafficPredictor

try:
    predictor = TrafficPredictor()
    print("Model Loaded!")
    
    test_data = {
        'hour_of_day': 18.0,
        'day_of_week': 2.0,
        'weather_condition': 'Clear',
        'road_type': 'Highway',
        'vehicle_count': 500.0,
        'average_speed': 10.0,
        'is_weekend': 0.0
    }
    
    print("Testing Heavy Congestion Input:", test_data)
    pred, probs = predictor.predict(test_data)
    print("Prediction:", pred)
    print("Probabilities:", probs)
    
except Exception as e:
    print("Error:", str(e))
