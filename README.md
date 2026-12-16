# Complete Weather Data Analysis and Weather Report System — Vijayawada (2025)

## 1. Project Title
**Complete Weather Data Analysis and Weather Report System (Vijayawada, Andhra Pradesh, India — 2025)**

---

## 2. Project Overview
This project implements a complete, reproducible Python data analysis, statistical exploration, interactive visualization, and machine learning evaluation pipeline for daily weather observations in **Vijayawada, Andhra Pradesh, India** across **2025**. Starting from verified hourly observations retrieved via the Open-Meteo Historical Weather Archive API, the system produces a validated daily dataset, exploratory and circular/linear statistical reports, four analytical visualizations inside a one-graph-at-a-time Tkinter desktop dashboard (`Previous` / `Next` navigation), three chronologically evaluated Scikit-learn regression models without target leakage, automated Markdown/HTML/PDF/text reports, and an executed Jupyter Notebook.

---

## 3. Problem Statement
Raw hourly weather archives contain thousands of records that are difficult to interpret directly. Citizens, students, and local planners need clear answers to practical questions:
- How do temperature, humidity, rainfall, and wind speed evolve across Vijayawada's seasons during 2025?
- Which months experience extreme heat, peak humidity, or concentrated monsoon rainfall?
- How accurately can non-temperature daily weather variables estimate daily average temperature under a strict chronological split without target leakage—and what are the honest limits of single-year weather data?

---

## 4. Project Objectives
1. **Data Collection:** Collect real historical hourly weather observations for 2025 using `requests` and aggregate them cleanly into daily records (handling wind direction as a circular variable).
2. **Data Cleaning & Preparation:** Validate missing values, duplicates, data types, physical bounds, 365-day continuity, and IQR outliers while preserving valid extreme weather events.
3. **Exploratory Data Analysis (EDA):** Analyze temperature, humidity, rainfall, wind speed, monthly metrics, and broad Indian seasonal summaries.
4. **Data Visualization & Single-Graph UI:** Generate four core Matplotlib/Seaborn graphs and display **only one graph at a time** in a Tkinter (`TkAgg`) dashboard with working **Previous** and **Next** navigation buttons and data-driven insights.
5. **Statistical Analysis:** Compute descriptive statistics, circular wind-direction metrics, and Pearson/Spearman correlation matrices.
6. **Machine Learning:** Train and compare Linear Regression, Decision Tree Regression, and Random Forest Regression on a chronological 80/20 split without target leakage.
7. **Storytelling & Reporting:** Publish clear Markdown, HTML, plain-text, and PDF reports plus a fully executed 12-section Jupyter Notebook.

---

## 5. Location and Study Period
- **Location:** Vijayawada, Andhra Pradesh, India
- **Coordinates Requested:** `16.5062° N, 80.6480° E` (Open-Meteo grid point returned: `16.48506° N, 80.65714° E`, elevation `49.0 m`)
- **Timezone:** `Asia/Kolkata` (`GMT+5:30`)
- **Study Period:** `2025-01-01` to `2025-12-31` (`365` days; `8,760` hourly records)

---

## 6. Dataset Source and Description
- **Source:** [Open-Meteo Historical Weather Archive API](https://open-meteo.com/en/docs/historical-weather-api)
- **Exact API Request URL:**
  `https://archive-api.open-meteo.com/v1/archive?latitude=16.5062&longitude=80.648&start_date=2025-01-01&end_date=2025-12-31&hourly=temperature_2m%2Crelative_humidity_2m%2Cprecipitation%2Crain%2Cwind_speed_10m%2Cwind_direction_10m&timezone=Asia%2FKolkata`
- **Raw Hourly File:** `data/weather_hourly_raw.csv` (`8,760` rows × `7` columns; `precipitation` and `rain` were identical across all `8,760` hours).
- **Daily Dataset (`data/weather.csv` and `data/weather_cleaned.csv`):** `365` rows × `8` columns:

| Column | Unit / Type | Daily Aggregation Method |
| :--- | :--- | :--- |
| `date_time` | `YYYY-MM-DD` (`datetime64`) | Calendar date (`2025-01-01` to `2025-12-31`) |
| `temperature` | °C (`float64`) | Mean of 24 hourly `temperature_2m` values |
| `max_temperature` | °C (`float64`) | Max of 24 hourly `temperature_2m` values |
| `min_temperature` | °C (`float64`) | Min of 24 hourly `temperature_2m` values |
| `humidity` | % (`float64`) | Mean of 24 hourly `relative_humidity_2m` values |
| `daily_rainfall` | mm (`float64`) | Sum of 24 hourly `rain` values |
| `wind_speed` | km/h (`float64`) | Mean of 24 hourly `wind_speed_10m` values |
| `wind_direction` | Degrees `[0, 360)` (`float64`) | Circular mean via `atan2(mean(sin), mean(cos)) mod 360` |

---

## 7. Technologies and Libraries Used
- **Language:** Python (`3.13`)
- **Data Manipulation:** `pandas`, `numpy`
- **Visualization & UI:** `matplotlib` (`TkAgg` & `PdfPages`), `seaborn`, `tkinter` (Python standard library)
- **Machine Learning:** `scikit-learn`, `joblib`
- **Interactive Notebook:** `jupyter` (`notebook`, `nbformat`, `nbclient`, `ipykernel`)
- **API Client:** `requests`

---

## 8. Project Directory Structure

```text
WeatherProject/
│
├── data/
│   ├── dataset_source.json
│   ├── weather.csv
│   ├── weather_cleaned.csv
│   └── weather_hourly_raw.csv
│
├── notebooks/
│   └── weather_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_collection.py
│   ├── data_cleaning.py
│   ├── statistical_analysis.py
│   ├── eda.py
│   ├── visualization.py
│   ├── dashboard.py
│   ├── machine_learning.py
│   └── weather_report.py
│
├── tests/
│   ├── test_stage5_navigation.py
│   ├── test_stage6_ml.py
│   └── test_stage7_report.py
│
├── outputs/
│   ├── graphs/
│   │   ├── temperature_analysis.png
│   │   ├── humidity_analysis.png
│   │   ├── rainfall_analysis.png
│   │   └── wind_speed_analysis.png
│   ├── model_results/
│   │   ├── actual_vs_predicted_temperature.png
│   │   ├── best_temperature_model.joblib
│   │   ├── model_comparison.csv
│   │   ├── model_evaluation_report.txt
│   │   ├── model_performance_comparison.png
│   │   ├── prediction_residuals.png
│   │   └── predictions.csv
│   └── reports/
│       ├── data_cleaning_report.txt
│       ├── descriptive_statistics.csv
│       ├── eda_insights.txt
│       ├── final_project_validation.txt
│       ├── monthly_humidity_analysis.csv
│       ├── monthly_rainfall_analysis.csv
│       ├── monthly_temperature_analysis.csv
│       ├── monthly_weather_summary.csv
│       ├── monthly_wind_analysis.csv
│       ├── outlier_summary.csv
│       ├── pearson_correlation.csv
│       ├── project_executive_summary.txt
│       ├── seasonal_weather_summary.csv
│       ├── spearman_correlation.csv
│       ├── stage8_notebook_validation.txt
│       ├── weather_analysis_report.html
│       ├── weather_analysis_report.md
│       └── weather_analysis_report.pdf
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 9. Installation Requirements
- Python **3.10+** (verified on Python `3.13.17`)
- `pip` package manager
- Tkinter (`tkinter` comes bundled with standard Windows Python installations)
- Internet access is only needed if you re-run `src/data_collection.py` against Open-Meteo; all downstream analysis scripts work offline using the saved `data/` files.

---

## 10. Virtual Environment Setup for Windows

**PowerShell:**
```powershell
cd WeatherProject
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Command Prompt (CMD):**
```cmd
cd WeatherProject
python -m venv .venv
.venv\Scripts\activate.bat
```

---

## 11. Dependency Installation Instructions
Install all dependencies from `requirements.txt`:
```powershell
pip install -r requirements.txt
```
Or install the core stack directly:
```powershell
pip install numpy pandas matplotlib seaborn scikit-learn jupyter requests joblib
```

---

## 12. How to Run Data Collection
> **Note:** Requires outbound HTTPS access to `archive-api.open-meteo.com`. Already collected files are included in `data/`.
```powershell
python -m src.data_collection
```
Generates `data/weather_hourly_raw.csv`, `data/weather.csv`, and `data/dataset_source.json`.

---

## 13. How to Run Data Cleaning
```powershell
python -m src.data_cleaning
```
Validates missing values (`0`), duplicates (`0`), types (`datetime64` + `float64`), physical constraints (`0` violations), and IQR outliers (preserving extreme weather events), writing `data/weather_cleaned.csv`, `outputs/reports/data_cleaning_report.txt`, and `outputs/reports/outlier_summary.csv`.

---

## 14. How to Run EDA and Statistical Analysis
```powershell
python -m src.statistical_analysis
python -m src.eda
```
Produces descriptive statistics, circular wind summaries, Pearson/Spearman correlation matrices, monthly/seasonal CSVs, and `outputs/reports/eda_insights.txt`.

---

## 15. How to Generate Visualizations
```powershell
python -m src.visualization
```
Generates and saves the four high-resolution PNG charts in `outputs/graphs/`:
1. `temperature_analysis.png`
2. `humidity_analysis.png`
3. `rainfall_analysis.png`
4. `wind_speed_analysis.png`

---

## 16. How to Launch the Interactive Dashboard
```powershell
python main.py
```
*(Or `python -m src.dashboard`)*

Launches the Tkinter desktop application (**Vijayawada Weather Analysis Dashboard – 2025**) displaying **only one graph at a time** in sequence (`1. Temperature Analysis` → `2. Humidity Analysis` → `3. Rainfall Analysis` → `4. Wind Speed Analysis`) with **Previous** / **Next** navigation buttons, graph counter (`Graph 1 of 4` … `Graph 4 of 4`), and data-driven insights below the active graph.

---

## 17. How to Train and Evaluate Machine Learning Models
```powershell
python -m src.machine_learning
```
Runs the chronological 80/20 split (`292` train / `73` test) without target leakage (`max_temperature` and `min_temperature` excluded), evaluates Linear Regression, Decision Tree Regressor, and Random Forest Regressor, and saves CSVs, `best_temperature_model.joblib`, three evaluation plots, and `model_evaluation_report.txt` inside `outputs/model_results/`.

---

## 18. How to Generate the Weather Report
```powershell
python -m src.weather_report
```
Generates `weather_analysis_report.md`, `weather_analysis_report.html`, `project_executive_summary.txt`, and `weather_analysis_report.pdf` in `outputs/reports/`.

---

## 19. How to Open and Execute the Jupyter Notebook
```powershell
jupyter notebook notebooks/weather_analysis.ipynb
```
*(Or `jupyter lab notebooks/weather_analysis.ipynb`)*

You can also re-execute it non-interactively via:
```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/weather_analysis.ipynb
```

---

## 20. How to Run Automated Tests
Run all automated unit, Tkinter widget navigation, ML leakage/parity, and report verification tests:
```powershell
python -m unittest discover -s tests -v
```

---

## 21. Key Findings and Results
- **Temperature:** Annual mean `28.55 °C` (std dev `2.61 °C`); daily high peaked at **`41.2 °C`** (`2025-05-13`), lowest minimum was **`16.8 °C`** (`2025-12-12`). Hottest month by average temperature was **June (`31.43 °C`)** and coolest was **December (`24.40 °C`)**.
- **Humidity:** Annual mean **`69.50%`**; ranged from **`38.96%`** (`2025-03-06`) to **`93.79%`** (`2025-10-13`). Most humid month was **October (`82.86%`)**; least humid was **June (`61.73%`)**.
- **Rainfall (`daily_rainfall > 0 mm`):** Annual total **`1207.7 mm`** across **`193` rainy days** and **`172` dry days**. Wettest month was **October (`293.5 mm`)**, driest was **January (`0.0 mm`)**, and wettest day reached **`70.7 mm`** (`2025-08-13`).
- **Wind:** Annual average wind speed **`8.89 km/h`** (peak **`24.48 km/h`** on `2025-10-28`); windiest month was **July (`12.69 km/h`)** and calmest was **February (`6.66 km/h`)**. Circular mean wind direction was **`170.81°`** (`R_bar = 0.1954`).
- **Correlations (Correlation ≠ Causation):** `humidity` vs `daily_rainfall` showed moderate positive correlation (`Pearson r = +0.5413`, `Spearman rho = +0.6488`); `temperature` vs `humidity` showed moderate negative correlation (`Pearson r = -0.4339`).

### Screenshots / Saved Visualizations
| Temperature Analysis | Humidity Analysis |
| :---: | :---: |
| ![Temperature Analysis](outputs/graphs/temperature_analysis.png) | ![Humidity Analysis](outputs/graphs/humidity_analysis.png) |

| Rainfall Analysis | Wind Speed Analysis |
| :---: | :---: |
| ![Rainfall Analysis](outputs/graphs/rainfall_analysis.png) | ![Wind Speed Analysis](outputs/graphs/wind_speed_analysis.png) |

| Actual vs Predicted Temperature | Model Comparison |
| :---: | :---: |
| ![Actual vs Predicted](outputs/model_results/actual_vs_predicted_temperature.png) | ![Model Comparison](outputs/model_results/model_performance_comparison.png) |

---

## 22. Model Comparison and Evaluation
Target: `temperature` | Leakage-free features (`7`): `humidity`, `daily_rainfall`, `wind_speed`, `wind_dir_sin`, `wind_dir_cos`, `month_sin`, `month_cos` | Chronological split: `292` train (`2025-01-01`–`2025-10-19`) / `73` test (`2025-10-20`–`2025-12-31`).

| Model | Train MAE | Train RMSE | Train R² | Test MAE (°C) | Test MSE | Test RMSE (°C) | Test R² |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Decision Tree Regressor** (`max_depth=5, min_samples_leaf=5`) | 0.5486 | 0.7366 | 0.8999 | 1.2165 | 2.1975 | **1.4824** | **-0.0039** |
| **Random Forest Regressor** (`n_estimators=200, max_depth=6, min_samples_leaf=3`) | 0.3524 | 0.4606 | 0.9609 | **1.1718** | 2.3254 | 1.5249 | -0.0624 |
| **Linear Regression** (`StandardScaler` + `LinearRegression`) | 0.8915 | 1.0875 | 0.7818 | 1.6034 | 3.3561 | 1.8320 | -0.5332 |

- **Best RMSE / R² Model:** `Decision Tree Regressor` (`Test RMSE = 1.4824 °C`, `Test R² = -0.0039`).
- **Best MAE Model:** `Random Forest Regressor` (`Test MAE = 1.1718 °C`).

---

## 23. Limitations
1. **Single-Year Scope (2025 Only):** `365` days cannot represent multi-year climate normals or inter-annual phenomena.
2. **Unseen Test Months in Chronological Split:** An 80/20 split trains on `Jan 1–Oct 19` and tests on `Oct 20–Dec 31`, leaving November and December absent from training, which explains negative test `R²` scores despite ~`1.2 °C` MAE.
3. **Not an Advance Forecast:** Same-day atmospheric variables estimate concurrent daily temperature rather than predicting future days in advance; one year of data does **not** establish reliable long-term forecasting ability.
4. **Correlation ≠ Causation:** Statistical correlations reflect shared seasonal cycles rather than direct cause-and-effect.
5. **Gridded Reanalysis Source:** Open-Meteo Archive provides gridded atmospheric reanalysis (`~0.1°–0.25°` resolution) rather than a physical ground-station gauge.

---

## 24. Future Improvements
- Collect **5–10+ years** of historical daily data so every season appears across multiple training and validation years.
- Engineer **lagged prior-day features** (`t-1`, `t-3`, `t-7`) for true next-day (`t+1`) forecasting.
- Evaluate additional models (e.g., gradient boosting) only under multi-year rolling time-series cross-validation.
- Include additional atmospheric predictors such as surface pressure, solar radiation, cloud cover, and dew point.

---

## 25. Acknowledgements & Data Attribution
- **Weather Data Source:** Historical hourly weather data provided by **[Open-Meteo](https://open-meteo.com/)** via the Open-Meteo Historical Weather Archive API (`archive-api.open-meteo.com`).
- Built with the open-source Python scientific ecosystem: NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, and Jupyter.
