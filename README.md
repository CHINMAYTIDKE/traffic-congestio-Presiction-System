# Traffic Congestion Prediction System - Enhanced Dashboard

## Project Overview
This project is an advanced, end-to-end Machine Learning web application utilizing Flask, scikit-learn, and Vanilla web technologies. It is specifically built for university-level presentations, showcasing the entire ML pipeline visually—from dataset upload to interactive Exploratory Data Analysis (EDA) dashboards, dynamically executed training, and robust probabilistic inference.

## Key Features
- **Dynamic Dataset Upload**: Users upload any standard CSV file mimicking the traffic features format (`hour_of_day`, `vehicle_count`, etc.).
- **Interactive Dashboard**: Features real-time stat generation. Missing values, summary statistics, and column counts are calculated using `pandas` and rendered directly on the browser using `Chart.js` components.
- **UI-Triggered Training**: Users click 'Train Model' directly from the browser interface. The backend dynamically fits a Random Forest Classifier on the uploaded data and calculates Accuracy, Precision, Recall, and F1 Score for live display.
- **Probabilistic Output**: The prediction system (`/predict`) provides both a discrete class label and exact confidence percentage scores across all possible outcomes.

## Project Structure
- `main.py`: The Flask router handling dataset uploads, dynamic API triggers, and HTML template rendering.
- `ml.py`: The core Machine Learning handler. Houses the `TrafficPredictor` class containing well-commented functions for extracting DataFrame stats, fitting pre-processing pipelines (`StandardScaler`, `LabelEncoder`), handling missing values via imputation, and computing multi-class classification metrics.
- `uploads/`: Secured folder to store user datasets during testing.
- `models/`: Automated export directory for serialized `traffic_model.pkl` weights.
- `templates/` and `static/`: HTML architecture accompanied by Modern, Dark-themed custom CSS and unminified Vanilla JS handling DOM manipulation, UI transitions, and Chart.js initialization.

## Quickstart

1. **Install Requirements**
   If you haven't already:
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch Application**
   Start the Flask application server:
   ```bash
   python main.py
   ```
   Open `http://localhost:5000` in any modern web browser. (The server will automatically hot-reload for easy code inspection).

3. **Workflow for Viva/Presentation**
   - Head to the home page, and securely upload `dataset.csv` (You can locate the dataset CSV generated previously in the root of this project folder).
   - Once successfully uploaded, you land on the **Dashboard**. Navigate through the auto-generated dataset previews and view the statistical breakdown cards.
   - Click the "Train Model" button. The beautiful progress UI simulates operations while the backend actually executes test-train splitting, numerical scaling, and tree algorithms (accessible in `ml.py`).
   - Upon success, review the live Model Metrics generated.
   - Click "Proceed to Prediction" and submit traffic metrics to observe the model's confidence breakdown live.
