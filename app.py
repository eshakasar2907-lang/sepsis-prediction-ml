from flask import Flask, render_template_string, request, make_response
import lightgbm as lgb
import joblib
import pandas as pd
import os
import csv
import sqlite3
from io import StringIO
from datetime import datetime

app = Flask(__name__)

# Load trained model
model = lgb.Booster(
    model_file="sepsis_lightgbm_model.txt"
)

feature_cols = joblib.load("feature_columns.pkl")

# Database configuration
DB_NAME = "prediction_history.db"


# Initialize database
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            probability REAL,
            HR REAL,
            O2Sat REAL,
            Temp REAL,
            SBP REAL,
            MAP REAL,
            DBP REAL,
            Resp REAL,
            Age REAL,
            Gender REAL,
            ICULOS REAL
        )
    """)

    conn.commit()
    conn.close()


init_db()


# Get saved prediction history
def get_history():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions ORDER BY id DESC")

    rows = cursor.fetchall()
    conn.close()

    history = []

    for row in rows:
        history.append({
            "date": row["date"],
            "probability": row["probability"],
            "values": {
                "HR": row["HR"],
                "O2Sat": row["O2Sat"],
                "Temp": row["Temp"],
                "SBP": row["SBP"],
                "MAP": row["MAP"],
                "DBP": row["DBP"],
                "Resp": row["Resp"],
                "Age": row["Age"],
                "Gender": row["Gender"],
                "ICULOS": row["ICULOS"]
            }
        })

    return history


# Model performance metrics
metrics = {
    "accuracy": "82.56%",
    "precision": "5.73%",
    "recall": "55.86%",
    "f1": "10.39%"
}


# Patient input fields
fields = [
    {"name": "HR", "label": "Heart Rate (bpm)"},
    {"name": "O2Sat", "label": "Oxygen Saturation (%)"},
    {"name": "Temp", "label": "Temperature (°C)"},
    {"name": "SBP", "label": "Systolic BP (mmHg)"},
    {"name": "MAP", "label": "Mean Arterial Pressure (mmHg)"},
    {"name": "DBP", "label": "Diastolic BP (mmHg)"},
    {"name": "Resp", "label": "Respiratory Rate"},
    {"name": "Age", "label": "Age (years)"},
    {"name": "Gender", "label": "Gender (0/1)"},
    {"name": "ICULOS", "label": "ICU Length of Stay (hours)"}
]


html = """
<!DOCTYPE html>
<html>
<head>
    <title>Sepsis Prediction System</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            font-family: Arial, sans-serif;
            background: #f1f5f9;
            color: #263445;
        }

        header {
            background: linear-gradient(135deg, #0b2239, #176b87);
            color: white;
            text-align: center;
            padding: 35px 15px;
        }

        header h1 {
            margin-bottom: 10px;
        }

        .navbar {
            background: #0b2239;
            padding: 15px;
            display: flex;
            justify-content: center;
            gap: 25px;
            flex-wrap: wrap;
        }

        .navbar a {
            color: white;
            text-decoration: none;
            font-weight: 600;
            font-size: 14px;
        }

        .navbar a:hover {
            color: #55d6e8;
        }

        .container {
            max-width: 1200px;
            margin: auto;
            padding: 25px;
        }

        .card {
            background: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 12px;
            box-shadow: 0 3px 12px rgba(0,0,0,0.07);
        }

        h2 {
            color: #0b5270;
            margin-top: 0;
        }

        .metrics {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
        }

        .metric-box {
            background: #eaf5fa;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }

        .metric-box h3 {
            color: #176b87;
            margin: 5px;
        }

        .metric-box p {
            margin-bottom: 0;
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 18px;
        }

        label {
            display: block;
            font-weight: bold;
            margin-bottom: 7px;
        }

        input {
            width: 100%;
            padding: 12px;
            border: 1px solid #cbd5e1;
            border-radius: 7px;
            font-size: 15px;
        }

        button {
            margin-top: 20px;
            padding: 13px 25px;
            background: #087c9e;
            color: white;
            border: none;
            border-radius: 7px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
        }

        button:hover {
            background: #075b78;
        }

        .result {
            background: #e7f5fb;
            border-left: 5px solid #087c9e;
            padding: 20px;
            border-radius: 8px;
            margin-top: 20px;
        }

        .error {
            color: #b91c1c;
            margin-top: 15px;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            min-width: 1200px;
        }

        th, td {
            padding: 12px;
            border-bottom: 1px solid #ddd;
            text-align: center;
            white-space: nowrap;
        }

        th {
            background: #0b2239;
            color: white;
        }

        tr:nth-child(even) {
            background: #f3f8fb;
        }

        .notice {
            background: #fff5df;
            border-left: 5px solid #d99a25;
            padding: 18px;
            border-radius: 7px;
        }

        .graph {
            max-width: 100%;
            height: auto;
        }

        footer {
            background: #0b2239;
            color: white;
            text-align: center;
            padding: 20px;
        }
    </style>
</head>

<body>

<header id="home">
    <h1>Sepsis Prediction System</h1>
    <p>AI-Powered Healthcare Research Dashboard</p>
    <p>Machine Learning | LightGBM | Flask</p>
</header>

<nav class="navbar">
    <a href="#home">Home</a>
    <a href="#performance">Model Performance</a>
    <a href="#prediction">Prediction</a>
    <a href="#history">History</a>
    <a href="#about">About Project</a>
</nav>

<div class="container">

    <div class="card">
        <h2>Welcome to the Dashboard</h2>
        <p>
            This project demonstrates a machine learning-based
            sepsis prediction research prototype.
        </p>
    </div>

    <div class="card" id="performance">
        <h2>Model Performance</h2>

        <div class="metrics">
            <div class="metric-box">
                <h3>{{ metrics.accuracy }}</h3>
                <p>Accuracy</p>
            </div>

            <div class="metric-box">
                <h3>{{ metrics.precision }}</h3>
                <p>Precision</p>
            </div>

            <div class="metric-box">
                <h3>{{ metrics.recall }}</h3>
                <p>Recall</p>
            </div>

            <div class="metric-box">
                <h3>{{ metrics.f1 }}</h3>
                <p>F1 Score</p>
            </div>
        </div>

        {% if graph_exists %}
        <h3>Feature Importance</h3>
        <img
            src="/static/feature_importance.png"
            alt="Feature Importance Graph"
            class="graph"
        >
        {% endif %}
    </div>

    <div class="card" id="prediction">
        <h2>Patient Data Input</h2>
        <p>Enter values to test the machine learning model.</p>

        <form method="POST" action="#prediction">

            <div class="form-grid">

                {% for field in fields %}
                <div>
                    <label>{{ field.label }}</label>

                    <input
                        type="number"
                        step="any"
                        name="{{ field.name }}"
                        required
                        value="{{ entered_values.get(field.name, '') }}"
                    >
                </div>
                {% endfor %}

            </div>

            <button type="submit">Predict</button>

        </form>

        {% if probability is not none %}
        <div class="result">
            <h3>Prediction Result</h3>
            <p>Model Output Score: <strong>{{ probability }}%</strong></p>
            <p>This is an experimental model output, not a medical diagnosis.</p>
        </div>
        {% endif %}

        {% if error %}
        <p class="error">{{ error }}</p>
        {% endif %}
    </div>

    <div class="card" id="history">

        <h2>Prediction History</h2>

        <a href="/export">
            <button type="button">Download History CSV</button>
        </a>

        <p>Previously submitted prediction records.</p>

        {% if history %}

        <div style="overflow-x:auto;">

            <table>
                <thead>
                    <tr>
                        <th>Date & Time</th>
                        <th>Prediction Score</th>
                        <th>Heart Rate (bpm)</th>
                        <th>Oxygen Saturation (%)</th>
                        <th>Temperature (°C)</th>
                        <th>Systolic BP (mmHg)</th>
                        <th>Mean Arterial Pressure (mmHg)</th>
                        <th>Diastolic BP (mmHg)</th>
                        <th>Respiratory Rate</th>
                        <th>Age (years)</th>
                        <th>Gender</th>
                        <th>ICU LOS (hours)</th>
                    </tr>
                </thead>

                <tbody>
                    {% for item in history %}
                    <tr>
                        <td>{{ item.date }}</td>
                        <td>{{ item.probability }}%</td>
                        <td>{{ item.values.HR }}</td>
                        <td>{{ item.values.O2Sat }}</td>
                        <td>{{ item.values.Temp }}</td>
                        <td>{{ item.values.SBP }}</td>
                        <td>{{ item.values.MAP }}</td>
                        <td>{{ item.values.DBP }}</td>
                        <td>{{ item.values.Resp }}</td>
                        <td>{{ item.values.Age }}</td>
                        <td>{{ item.values.Gender }}</td>
                        <td>{{ item.values.ICULOS }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>

        </div>

        {% else %}
        <p>No predictions yet.</p>
        {% endif %}

    </div>

    <div class="card" id="about">
        <h2>About Project</h2>

        <p>
            The Sepsis Prediction System is an academic project
            developed using Python, Flask, Pandas and LightGBM.
        </p>

        <p>
            It demonstrates how machine learning can process
            selected input features and generate a model output.
        </p>
    </div>

    <div class="card">
        <h2>Important Limitations</h2>

        <div class="notice">
            This application is an academic research prototype
            only. It is not clinically validated and must not
            be used for diagnosis, treatment or real patient
            decisions. Its low precision means false positive
            predictions are a significant concern.
        </div>
    </div>

</div>

<footer>
    <p>Sepsis Prediction System | Academic Project</p>
</footer>

</body>
</html>
"""


# Export prediction history to CSV
@app.route("/export")
def export_history():

    output = StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Date & Time",
        "Prediction Score",
        "Heart Rate",
        "Oxygen Saturation",
        "Temperature",
        "Systolic BP",
        "Mean Arterial Pressure",
        "Diastolic BP",
        "Respiratory Rate",
        "Age",
        "Gender",
        "ICU LOS"
    ])

    for item in get_history():
        v = item["values"]

        writer.writerow([
            item["date"],
            item["probability"],
            v["HR"],
            v["O2Sat"],
            v["Temp"],
            v["SBP"],
            v["MAP"],
            v["DBP"],
            v["Resp"],
            v["Age"],
            v["Gender"],
            v["ICULOS"]
        ])

    response = make_response(output.getvalue())

    response.headers["Content-Disposition"] = (
        "attachment; filename=prediction_history.csv"
    )

    response.headers["Content-Type"] = "text/csv"

    return response


# Main dashboard route
@app.route("/", methods=["GET", "POST"])
def home():

    probability = None
    error = None
    entered_values = {}

    if request.method == "POST":

        try:

            # Read all 10 input values
            values = {}

            for field in fields:
                name = field["name"]
                values[name] = float(request.form[name])
                entered_values[name] = request.form[name]

            # Prepare model features
            feature_values = values.copy()

            # Missing-value indicator features
            feature_values["HR_missing"] = 0
            feature_values["O2Sat_missing"] = 0
            feature_values["Temp_missing"] = 0

            # Match exact training feature order
            input_df = pd.DataFrame(
                [[feature_values.get(col, 0) for col in feature_cols]],
                columns=feature_cols
            )

            # Model prediction
            prediction = float(model.predict(input_df)[0])

            probability = round(prediction * 100, 2)

            # Save prediction permanently in SQLite
            prediction_date = datetime.now().strftime(
                "%d-%m-%Y %H:%M"
            )

            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO predictions
                (date, probability, HR, O2Sat, Temp, SBP, MAP,
                 DBP, Resp, Age, Gender, ICULOS)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                prediction_date,
                probability,
                values["HR"],
                values["O2Sat"],
                values["Temp"],
                values["SBP"],
                values["MAP"],
                values["DBP"],
                values["Resp"],
                values["Age"],
                values["Gender"],
                values["ICULOS"]
            ))

            conn.commit()
            conn.close()

        except Exception as e:
            error = "Error: " + str(e)

    # Load saved history from database
    history = get_history()

    return render_template_string(
        html,
        fields=fields,
        metrics=metrics,
        probability=probability,
        error=error,
        history=history,
        entered_values=entered_values,
        graph_exists=os.path.exists(
            "static/feature_importance.png"
        )
    )


if __name__ == "__main__":
    app.run(debug=True)