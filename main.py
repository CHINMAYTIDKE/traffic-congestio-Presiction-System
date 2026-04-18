from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
import os
from ml import TrafficPredictor

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

predictor = TrafficPredictor()

@app.route('/', methods=['GET', 'POST'])
def index():
    """Upload interface to begin the workflow"""
    if request.method == 'POST':
        if 'dataset' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        file = request.files['dataset']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        if file and file.filename.endswith('.csv'):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            # Proceed to dashboard insights
            return redirect(url_for('dashboard', filename=filename))
        return jsonify({'error': 'Invalid file type. Only CSV is allowed.'}), 400
    
    return render_template('index.html')

@app.route('/dashboard/<filename>')
def dashboard(filename):
    """Renders the Chart.js powered visualization dashboard for the dataset"""
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        return "File not found", 404
        
    try:
        stats = predictor.get_dataset_stats(filepath)
        return render_template('dashboard.html', stats=stats, filename=filename)
    except Exception as e:
        return f"Error computing stats: {str(e)}", 500

@app.route('/train', methods=['POST'])
def train():
    """Triggered via JS to train the model dynamically"""
    data = request.json
    filename = data.get('filename')
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
        
    try:
        metrics = predictor.train_on_dataset(filepath)
        return jsonify({'success': True, 'metrics': metrics})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_ui')
def predict_ui():
    """Returns the form for actual ML predictions"""
    if not predictor.trained:
        return "Model not found. Please train the model from the dashboard first.", 400
        
    import joblib
    try:
        artifacts = joblib.load(predictor.model_path)
    except:
        return "Error loading trained artifacts.", 500
        
    features = artifacts.get('expected_features', [])
    num_cols = artifacts.get('num_cols', [])
    cat_cols = artifacts.get('cat_cols', [])
    
    cat_classes = {}
    for c in cat_cols:
        le = predictor.encoders.get(c)
        if le:
            cat_classes[c] = list(le.classes_)
            
    return render_template('predict_ui.html', 
                           features=features, 
                           num_cols=num_cols, 
                           cat_cols=cat_cols, 
                           cat_classes=cat_classes)

@app.route('/predict', methods=['POST'])
def predict():
    """Outputs the probability and string prediction"""
    if not predictor.trained:
        return "Model not found. Please train the model from the dashboard first.", 500
        
    try:
        # Load form data dynamically
        input_data = dict(request.form)
        
        # Clean inputs dynamically
        for key in input_data:
            val = input_data[key].strip()
            try:
                input_data[key] = float(val)
            except ValueError:
                input_data[key] = val
                
        prediction, prob_dict = predictor.predict(input_data)
        max_prob = (prob_dict.get(prediction, 0)) * 100
        
        # Optional simpler interpretation
        if max_prob > 85:
            certainty = "Highly Confident"
        elif max_prob > 60:
            certainty = "Moderate Confidence"
        else:
            certainty = "Low Confidence"
            
        return render_template('result.html', 
                               prediction=prediction, 
                               prob_dict=prob_dict, 
                               max_prob=max_prob,
                               certainty=certainty,
                               input_features=input_data)
                               
    except Exception as e:
        return f"An error occurred: {str(e)}", 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
