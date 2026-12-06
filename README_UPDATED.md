# Accident Pattern Analysis - Updated

## Main changes
- Government dashboard removes Vehicle & Driver Age and Road & Traffic Engineering sections.
- Government Recommendations lets authority choose City or Accident Cause and generates 5-8 data-supported preventive suggestions.
- Public Traveller starts with City only.
- Map centers on the city and destination is selected by clicking the map.
- OSRM provides driving route alternatives; the app ranks them by historical accident-coordinate exposure.
- Live GPS tracking checks the nearest historical accident location and gives 5 km / 2 km / 1 km alerts.
- Browser speech synthesis is used for voice warnings; no paid voice API is required.

## Install
### For Streamlit app:
```bash
pip install -r requirements.txt
```

### For Flask (HTML pages) app:
```bash
pip install -r requirements.txt -r requirements_web.txt
```

## Run
### Option A: Standard HTML Page (Flask Web Server) - RECOMMENDED
```bash
python app_web.py
```
Then open `http://127.0.0.1:5000` in your web browser.

### Option B: Streamlit App
```bash
streamlit run app.py
```

## Train model if needed
```bash
python train_model.py
```

## Important
The safest route is an academic historical-exposure ranking, not a guarantee of real-world safety or current traffic conditions. OSRM is used as the free routing service.

