# Internals_Basics

MLOps Lab CIE submission for FleetTrack fuel cost prediction.

GitHub username: `Yashvign`  
Email: `yashvign@gmail.com`

> Note: the question paper requires the repository name `Internals_Basics`. If an older local folder exists as `Internal_Basics`, use this `Internals_Basics` folder for submission because the grader checks the exact spelling.

## Run

```powershell
cd Internals_Basics\MLOPs_Lab_CIE
pip install -r requirements.txt
python src\train.py
python src\predict_cli.py --trip_distance_km 332.4 --vehicle_age_years 9 --load_weight_tons 3.7 --route_type 2 --result-path step2_s3.json
uvicorn src.api:app --host 0.0.0.0 --port 9000
python src\retrain.py
```

## Docker

```powershell
cd Internals_Basics\MLOPs_Lab_CIE
docker build -t fleettrack-predictor:v1 .
docker run fleettrack-predictor:v1 --trip_distance_km 332.4 --vehicle_age_years 9 --load_weight_tons 3.7 --route_type 2
```
