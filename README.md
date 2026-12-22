# Sepsis Prediction Using Machine Learning

## Project Overview
This project is an AI-based Sepsis Prediction system developed using Machine Learning. It uses patient-related input parameters to generate a prediction score through a trained LightGBM model.

The project includes a Flask-based web dashboard for entering input values and viewing prediction results.

## Features
- Machine Learning prediction using LightGBM
- Interactive Flask web dashboard
- 10 input parameters
- Prediction result display
- Model performance metrics
- Feature importance visualization
- Prediction history using SQLite
- CSV export functionality

## Technologies Used
- Python
- Flask
- LightGBM
- Pandas
- Joblib
- SQLite
- HTML and CSS

## Input Parameters
1. Heart Rate (HR)
2. Oxygen Saturation (O2Sat)
3. Temperature (Temp)
4. Systolic Blood Pressure (SBP)
5. Mean Arterial Pressure (MAP)
6. Diastolic Blood Pressure (DBP)
7. Respiratory Rate (Resp)
8. Age
9. Gender
10. ICU Length of Stay (ICULOS)

## Model Performance
- Accuracy: 82.56%
- Precision: 5.73%
- Recall: 55.86%
- F1 Score: 10.39%

## Project Structure
```text
sepsis_prediction/
│
├── app.py
├── README.md
├── sepsis_lightgbm_model.txt
├── feature_columns.pkl
├── prediction_history.db
└── static/
    └── feature_importance.png
```

## How to Run the Project

1. Install Python.
2. Open the project folder in VS Code.
3. Activate the virtual environment:
   `.venv\Scripts\Activate.ps1`
4. Install required libraries if needed:
   `pip install flask lightgbm joblib pandas`
5. Run the application:
   `python app.py`
6. Open your browser and visit:
   `http://127.0.0.1:5000`

## Limitations
This project is an academic machine learning prototype. It is not clinically validated and must not be used for medical diagnosis or treatment decisions.

The model has low precision, so its predictions require careful interpretation.

## Future Scope
- Improve model performance
- Add more visualization features
- Improve dashboard design
- Explore secure cloud deployment

## Author
AI & Data Science Student
## Project Screenshots

### Main Dashboard
![Dashboard](<static/WhatsApp Image 2026-12-22 at 12.37.43 PM.jpeg>)

### Prediction Result
![Prediction](<static/WhatsApp Image 2026-12-22 at 12.38.06 PM.jpeg>)

### Prediction History
![Prediction History](<static/WhatsApp Image 2026-12-22 at 12.38.51 PM.jpeg>)

### Additional Screenshot
![Additional Screenshot](<static/WhatsApp Image 2026-12-22 at 12.39.12 PM.jpeg>)