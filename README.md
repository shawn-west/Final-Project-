
# NYC Taxi Demand Prediction

## Project Overview

This project uses machine learning to predict hourly taxi pickup demand across New York City. The objective is to help taxi fleet operators identify high-demand locations and make more informed driver allocation decisions.

Developed for ECON 3916: Statistics and Machine Learning at Northeastern University.

## Live Dashboard

[NYC Taxi Demand Predictor](https://ml-stats-shawn-west-final-project.streamlit.app)

The interactive dashboard allows users to:

- Explore taxi demand by date, hour and borough
- Visualize predicted demand through a geographic heatmap
- Compare actual and predicted taxi pickups
- Identify the top 10 busiest taxi zones
- Explore model performance and feature importance
- Examine empirical prediction uncertainty

## Dataset

The dataset comes from the NYC Taxi and Limousine Commission (TLC) Yellow Taxi Trip Records for January 2025.

[NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

- Original records: 3,475,226
- Cleaned trip records: 3,465,683
- Taxi zones: 259
- Hourly demand observations: 192,696
- Final modeling observations: 149,184

Individual taxi trips were aggregated by pickup location and hour to construct the prediction target.

## Methodology

### Feature Engineering

The following predictors were used:

- Pickup location
- Hour of day
- Day of week
- Weekend indicator
- Demand from the previous hour
- Demand from the previous day
- Demand from the previous week
- Rolling 24-hour average demand

Historical features were constructed using previous observations to prevent target leakage.

### Machine Learning

Three approaches were evaluated:

1. Persistence Baseline
2. Linear Regression
3. Random Forest Regression

A chronological train/test split was used to preserve the temporal structure of the dataset.

- Training: January 8–26, 2025
- Testing: January 27–31, 2025

Five-fold expanding-window cross-validation was used to evaluate the consistency of the machine learning models.

## Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence Baseline | 5.6049 | 18.5314 | 0.9020 |
| Linear Regression | 4.2264 | 12.7326 | 0.9538 |
| Random Forest | 3.6058 | 11.4966 | 0.9623 |

### Cross-Validation Results

| Model | Mean MAE | Standard Deviation |
|---|---:|---:|
| Linear Regression | 5.2184 | 0.8858 |
| Random Forest | 4.4525 | 0.6513 |

Random Forest achieved the strongest predictive performance across all evaluation metrics.

## Key Findings

- Random Forest reduced MAE by 35.67% compared to the persistence baseline.
- Random Forest reduced MAE by 14.68% compared to Linear Regression.
- Demand from the previous hour accounted for approximately 81% of Random Forest feature importance.
- Historical demand was the strongest source of predictive information.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- GeoPandas
- Plotly
- Streamlit
- Google Colab
- GitHub

## Running the Dashboard Locally

Clone the repository:

```bash
git clone https://github.com/shawn-west/Final-Project-.git
cd Final-Project-
```

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Launch the application:

```bash
python3 -m streamlit run app.py
```

## Video

[Watch the 3-minute project presentation](YOUR_YOUTUBE_LINK)

## Q&A

Questions and answers are available in the [Issues tab](../../issues).

## Stakeholder Recommendation

Taxi fleet operators could use hourly demand predictions to identify locations with high anticipated pickup activity and inform driver allocation decisions.

Random Forest is the preferred model because it demonstrated lower prediction errors and more consistent performance across validation periods.

## Limitations

- The dataset only covers January 2025.
- Predictions require recent historical demand observations.
- Recorded taxi pickups do not capture unmet passenger demand.
- Feature importance does not establish causation.
- Uncertainty estimates are descriptive rather than independently calibrated.
- The dashboard displays historical test-set predictions rather than live forecasts.

## Future Improvements

- Incorporate additional months of taxi demand data.
- Include weather, holidays and major events.
- Develop a real-time data ingestion pipeline.
- Implement calibrated prediction intervals.
- Evaluate driver allocation strategies using predicted demand.

## Author

Shawn Tribuce

Data Science and Economics

Northeastern University
