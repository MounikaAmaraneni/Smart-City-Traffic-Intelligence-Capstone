Part3 - Machine learning - Smart City Traffic Intelligence System 
Overview
Part 3 applies machine learning, deep learning and MLOps to historical traffic and weather data from the Metro Interstate Traffic Volume dataset. The objectives are to predict traffic volume, identify congestion patterns, classify proxy accident-risk conditions and recommend suitable travel times.



Project Structure

part3\_machinelearning/
├── models/                 # Training scripts and saved models
├── mlflow/                 # Experiment tracking and model versioning
├── deployment/             # FastAPI prediction service
├── monitoring/             # Error monitoring and alerting
├── recommendation\_system/  # Travel-time recommendation engine
├── outputs/                # Evaluation results, predictions and plots
├── responsible\_ai\_report.docx
└── README.md



Tasks Implemented



|Task|Implementation|
|-|-|
|1. Supervised learning|Linear Regression and Random Forest Regressor for traffic volume; Logistic Regression and Random Forest Classifier for proxy accident risk.|
|2. Unsupervised learning|K-means clustering and association rule mining to identify traffic patterns.|
|3. Deep learning and explainability|LSTM for next-hour traffic prediction and SHAP analysis of a comparable Random Forest model.|
|4. Advanced AI technique|MLflow experiment tracking of parameters, metrics and model artifacts.|
|5. Recommendation system|Historical hourly traffic analysis filtered by day type, weather and preferred travel hours.|
|6. MLOps|Model version labels, FastAPI deployment simulation, prediction error monitoring and PASS/ALERT reporting.|
|7. Responsible AI|Discussion of sampling bias, proxy labels, fairness, governance and sustainability.|



Dependencies
Install the required Python packages in your environment:
-- powershell
python -m pip install pandas numpy scikit-learn matplotlib mlxtend tensorflow shap mlflow joblib fastapi uvicorn pydantic

Run Part 2 first to generate part2\_python/data/cleaned\_traffic.csv and part2\_python/data/traffic\_features.csv.



How to Run
Run the following commands from the Capstone repository root using PowerShell.

1. Supervised Machine Learning

python .\\part3\_machinelearning\\models\\Classifcation\_model.py
python .\\part3\_machinelearning\\models\\regression\_model.py

Classification is evaluated using accuracy, precision, recall, F1-score and ROC AUC. Regression is evaluated using MAE and R-squared. The Random Forest Regressor and its feature column list are saved for deployment.

2. Unsupervised Machine Learning

python .\\part3\_machinelearning\\models\\UnsupervisedLearning\_model.py
Generates traffic clusters, cluster summaries and association rules ranked by lift.

3. Deep Learning and Explainability
python .\\part3\_machinelearning\\models\\Traffic\_DL\_LTSM.py

Trains an LSTM using historical 24-hour traffic sequences. Generates evaluation results, prediction plots, training loss plots and SHAP explanations for the comparable Random Forest model.

4. MLflow and Model Versioning
Experiment tracking is integrated into supervised model training. Generate the model version comparison after running the regression script:

python .\\part3\_machinelearning\\mlflow\\model\_versioning.py

Start the MLflow UI:

cd .\\part3\_machinelearning\\mlflow
python -m mlflow ui --backend-store-uri sqlite:///mlflow\_tracking.db --port 5000

Open http://127.0.0.1:5000 and select the Smart\_city\_Traffic\_Prediction experiment. Model version labels are project-defined tags rather than formal registry versions. Retain the tracking database and associated model artifacts; historical artifact paths may need adjustment when moving the repository.

5. Traffic Recommendation System
From the repository root:

python .\\part3\_machinelearning\\recommendation\_system\\traffic\_recomendation.py



Enter the day type, optional weather condition and preferred travel hours. The system recommends up to three lower-traffic hourly windows based on historical averages, subject to sufficient observations.

6. Deployment Simulation
From the repository root:

cd .\\part3\_machinelearning\\deployment
python -m uvicorn model\_deployment:app --reload --port 8000

Open http://127.0.0.1:8000/docs and test the POST /predict endpoint with the following example:

json
{
"date\_time": "2026-11-27T17:00:00",
"weather\_main": "Clouds",
"temp": 295,
"rain\_1h": 0,
"snow\_1h": 0,
"clouds\_all": 40,
"is\_holiday": 0
}

Temperature is supplied in Kelvin. The API returns predicted traffic volume, model name and version label. This is a local deployment simulation, not a live traffic service.

7. Monitoring and Alerting
From the repository root, after generating the model version comparison:
python .\\part3\_machinelearning\\monitoring\\model\_monitoring.py

The script compares simulated prediction errors against a threshold of 1.5 times the reference MAE and reports PASS (Normal) or ALERT (Requires investigation). Results are saved in monitoring/monitoring\_results.csv.

Generated Outputs

* Classification and regression evaluation results
* Traffic clusters, cluster summaries and association rules
* LSTM predictions, training loss and model comparison
* SHAP summary, importance plot and feature importance results
* Saved model artifacts, MLflow experiment records and model version comparison
* Monitoring results



Accident Data Declaration and Limitations
No real accident dataset was sourced for this project. A documented proxy accident-risk label was constructed using high or severe congestion combined with adverse weather or reduced visibility. The classifier predicts this proxy label, not actual accident occurrence or accident probability.

The dataset represents a single highway corridor and historical observations. Recommendations focus on travel timing rather than alternative route selection. Monitoring scenarios are simulated, and SHAP explanations apply to the comparable Random Forest model rather than directly to the LSTM. Further validation and human oversight are required before real-world use.

