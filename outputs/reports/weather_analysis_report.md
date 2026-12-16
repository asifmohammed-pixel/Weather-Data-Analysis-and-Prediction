# Vijayawada Weather Data Analysis and Prediction (2025)

---

## 1. Title Page

- **Project Title:** Vijayawada Weather Data Analysis and Prediction
- **Location:** Vijayawada, Andhra Pradesh, India (Lat `16.5062`, Lon `80.648`, Grid Elevation `49.0 m`)
- **Study Period:** 1 January 2025 to 31 December 2025 (`365` daily records)
- **Data Source:** Open-Meteo Historical Weather Archive API
- **Project Overview:** An end-to-end Python data analysis, statistical exploration, interactive visualization, and machine learning evaluation project examining daily temperature, humidity, rainfall, and wind patterns across Vijayawada during 2025.

---

## 2. Introduction

### Purpose of the Project
Weather affects daily life, agriculture, water management, energy demand, and public safety. This project transforms raw hourly weather archive measurements for Vijayawada into clean daily records, visual summaries, statistical insights, and leakage-free regression experiments.

### Importance of Weather Data Analysis
Turning thousands of raw hourly measurements into structured monthly, seasonal, and statistical views helps non-technical readers understand when heat peaks, how monsoon moisture behaves, how unevenly rainfall arrives, and why single-year machine learning models have strict forecasting limits.

### Project Objectives
1. Collect real historical hourly weather observations for 2025 and aggregate them cleanly into daily records.
2. Clean, validate, and verify all daily records without fabricating missing values or deleting valid weather extremes.
3. Perform Exploratory Data Analysis (EDA) across temperature, humidity, rainfall, wind speed, months, and seasons.
4. Compute descriptive statistics and Pearson/Spearman correlations while respecting circular wind direction.
5. Build four analytical visualizations and a one-graph-at-a-time Tkinter navigation dashboard.
6. Train and honestly evaluate three Scikit-learn regression models without target leakage.
7. Communicate findings clearly through reproducible reports for academic review.

---

## 3. Dataset Description

- **Data Source:** Open-Meteo Historical Weather Archive API (`timezone=Asia/Kolkata`)
- **Original API Query URL:** `https://archive-api.open-meteo.com/v1/archive?latitude=16.5062&longitude=80.648&start_date=2025-01-01&end_date=2025-12-31&hourly=temperature_2m%2Crelative_humidity_2m%2Cprecipitation%2Crain%2Cwind_speed_10m%2Cwind_direction_10m&timezone=Asia%2FKolkata`
- **Raw Hourly Archive:** `8760` hourly rows (`24` hours × `365` days) saved untouched in `data/weather_hourly_raw.csv`.
- **Daily Dataset (`data/weather_cleaned.csv`):** `365` rows × `8` columns (`2025-01-01` to `2025-12-31`).
- **Variables:**
  - `date_time`: Calendar date (`datetime64`, 2025-01-01 to 2025-12-31)
  - `temperature`: Daily mean air temperature at 2 m (°C)
  - `max_temperature`: Daily maximum air temperature at 2 m (°C)
  - `min_temperature`: Daily minimum air temperature at 2 m (°C)
  - `humidity`: Daily mean relative humidity at 2 m (%)
  - `daily_rainfall`: Total daily rain (mm)
  - `wind_speed`: Daily mean wind speed at 10 m (km/h)
  - `wind_direction`: Daily circular mean wind direction at 10 m (°)

### Data Preparation & Cleaning Summary
- **Missing values:** `0` across all columns (`0.0%`); no imputation or fabricated values were needed.
- **Duplicates:** `0` duplicate rows, `0` duplicate daily dates, and `0` duplicate raw hourly timestamps.
- **Type & constraint validation:** `0` conversion errors and `0` physical domain violations (`humidity` within 0–100%, non-negative rain and wind speed, `min_temperature <= temperature <= max_temperature`).
- **Outlier handling (IQR method):** `2` low-humidity days, `45` heavy-rainfall days (`> 8.25 mm`, up to `70.7 mm`), and `2` high-wind days (`> 18.59 km/h`, up to `24.48 km/h`) were **flagged and preserved** as genuine tropical weather extremes rather than deleted.

---

## 4. Exploratory Data Analysis (EDA)

### Overview of 2025 Patterns
- **Temperature:** Averaged `28.55 °C` (std dev `2.60 °C`), with an average daily high-low swing of `9.62 °C`. Daily highs peaked at `41.2 °C` on `2025-05-13`, while the coolest morning low reached `16.8 °C` on `2025-12-12`.
- **Humidity:** Averaged `69.50%` (std dev `9.59%`), spanning from `38.96%` (`2025-03-06`) to `93.79%` (`2025-10-13`).
- **Rainfall:** Totaled `1207.7 mm` across `193` rainy days (`daily_rainfall > 0 mm`) and `172` dry days, averaging `3.31 mm/day` overall and peaking at `70.7 mm` on `2025-08-13`.
- **Wind Speed & Direction:** Wind speed averaged `8.89 km/h` (range `3.36` to `24.48 km/h` on `2025-10-28`). Using circular statistics, the annual circular mean wind direction was `170.81°`.

### Monthly Weather Summary (2025)
| month | month_name | days | average_temperature | max_temperature | min_temperature | average_humidity | total_rainfall | rainy_days | average_wind_speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | January | 31 | 24.9177 | 33.8 | 18.1 | 68.8401 | 0 | 0 | 7.1441 |
| 2 | February | 28 | 28.1743 | 37.5 | 19.9 | 63.5268 | 0.4 | 3 | 6.661 |
| 3 | March | 31 | 30.1233 | 40.8 | 22.3 | 62.3306 | 5.1 | 6 | 8.6888 |
| 4 | April | 30 | 31.3979 | 40.9 | 23.6 | 64.8903 | 31 | 18 | 8.8581 |
| 5 | May | 31 | 31.0571 | 41.2 | 25.3 | 69.0054 | 150 | 24 | 8.1648 |
| 6 | June | 30 | 31.4349 | 39.6 | 24.9 | 61.7333 | 89.7 | 19 | 11.1907 |
| 7 | July | 31 | 29.9103 | 37.8 | 24.7 | 68.6223 | 136.1 | 25 | 12.6887 |
| 8 | August | 31 | 28.9048 | 36.8 | 24 | 74.7849 | 251.7 | 28 | 10.2638 |
| 9 | September | 30 | 28.2724 | 35.3 | 23.5 | 79.6611 | 213.4 | 26 | 8.9169 |
| 10 | October | 31 | 27.1816 | 35.2 | 21.6 | 82.8575 | 293.5 | 30 | 9.1355 |
| 11 | November | 30 | 26.9594 | 34.3 | 20 | 67.9986 | 28.2 | 10 | 7.8678 |
| 12 | December | 31 | 24.3953 | 32.3 | 16.8 | 69.0618 | 8.6 | 4 | 6.8844 |

### Seasonal Weather Summary (Broad 2025 Indian Groupings — Single-Year Snapshot)
| season | days | average_temperature | max_temperature | min_temperature | average_humidity | total_rainfall | rainy_days | average_wind_speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Winter (Jan-Feb) | 59 | 26.4632 | 37.5 | 18.1 | 66.3185 | 0.4 | 3 | 6.9148 |
| Pre-monsoon (Mar-May) | 92 | 30.8536 | 41.2 | 22.3 | 65.4144 | 186.1 | 48 | 8.5674 |
| Southwest monsoon (Jun-Sep) | 122 | 29.6269 | 39.6 | 23.5 | 71.2087 | 690.9 | 98 | 10.7767 |
| Post-monsoon (Oct-Dec) | 92 | 26.1703 | 35.2 | 16.8 | 73.3637 | 330.3 | 44 | 7.9636 |

*Note: These four seasons are broad meteorological groupings applied to a single calendar year (2025).*

### Visual Storytelling: Core Weather Charts

#### Chart 1: Temperature Analysis — Daily Trends, Extremes, and Annual Reference
![Temperature Analysis](../graphs/temperature_analysis.png)

- **What it shows:** Full-year daily average, maximum, and minimum temperature curves with the shaded daily min–max band and the `28.55 °C` annual mean reference line.
- **Main observation:** Temperatures climb rapidly from winter into the pre-monsoon peak (`41.2 °C` in May; hottest monthly average `31.43 °C` in June), moderate once monsoon clouds arrive, and fall to their lowest point in December (`24.40 °C` average, `16.8 °C` min on `2025-12-12`).
- **Why it matters:** Shows both the intense pre-monsoon heat load and the sharp narrowing of the day–night temperature swing during humid monsoon months.

#### Chart 2: Humidity Analysis — Trends, Distribution, and Temperature Relationship
![Humidity Analysis](../graphs/humidity_analysis.png)

- **What it shows:** Daily relative humidity across 2025, the overall distribution histogram/KDE, and the scatter relationship with daily average temperature.
- **Main observation:** Humidity is lowest in dry pre-monsoon/early-June days (June avg `61.73%`, single-day low `38.96%`), rises steadily through the monsoon, and peaks in October (`82.86%`). Temperature and humidity correlate negatively (`r = -0.4339`).
- **Why it matters:** Explains why pre-monsoon heat is dry while monsoon and post-monsoon days feel cooler yet noticeably muggier.

#### Chart 3: Rainfall Analysis — Daily Spikes, Monthly Totals, and Skewed Distribution
![Rainfall Analysis](../graphs/rainfall_analysis.png)

- **What it shows:** Daily rainfall bars (highlighting heavy events above the `8.25 mm` IQR bound in red), monthly rainfall totals, and the 365-day rainfall histogram.
- **Main observation:** Rainfall is heavily concentrated between May and October. October recorded the highest monthly rainfall (`293.5 mm`), January recorded `0.0 mm`, and a few intense bursts (led by `70.7 mm` on `2025-08-13`) drive a large portion of the `1207.7 mm` annual total.
- **Why it matters:** Demonstrates why daily average rainfall (`3.31 mm`) hides the real flood/runoff risk from episodic heavy monsoon and post-monsoon rain days.

#### Chart 4: Wind Speed Analysis — Trends, Distribution, and Temperature Relationship
![Wind Speed Analysis](../graphs/wind_speed_analysis.png)

- **What it shows:** Daily wind speed trend, wind speed distribution, and wind speed plotted against daily average temperature colored by humidity.
- **Main observation:** Winds strengthen markedly during the Southwest monsoon, peaking in July (`12.69 km/h` monthly average) compared with calm winter conditions in February (`6.66 km/h`), while a sharp post-monsoon spike reached `24.48 km/h` on `2025-10-28`.
- **Why it matters:** Highlights seasonal monsoon circulation and short-lived post-monsoon storm gusts even when annual linear correlation with temperature (`r = +0.1948`) is weak.

---

## 5. Statistical Analysis

### Descriptive Statistics (All 7 Daily Variables)
| variable | mean | median | mode | min | max | std_dev | iqr | skewness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| temperature | 28.5535 | 28.4958 | 24.6875 | 23.2625 | 34.6208 | 2.605 | 3.6458 | -0.034 |
| max_temperature | 33.9186 | 33.7 | 32.3 | 26.4 | 41.2 | 3.1375 | 5 | 0.128 |
| min_temperature | 24.2992 | 24.9 | 25.3 | 16.8 | 30.2 | 2.8743 | 3.9 | -0.511 |
| humidity | 69.5009 | 67.6667 | 65.5 | 38.9583 | 93.7917 | 9.5913 | 12.1667 | 0.1913 |
| daily_rainfall | 3.3088 | 0.1 | 0 | 0 | 70.7 | 7.8461 | 3.3 | 4.568 |
| wind_speed | 8.8865 | 8.4417 | 5.1042 | 3.3583 | 24.4792 | 3.2995 | 4.9708 | 0.8206 |
| wind_direction | 174.8585 | 166.8358 | 36.5 | 0.9709 | 358.3255 | 85.428 | 164.1563 | 0.0454 |

*Circular Note:* `wind_direction` wraps around `0° = 360°`, so ordinary linear mean/median/skewness are not physically meaningful; its circular mean is `170.81°` (`R_bar = 0.1954`).

### Pearson Correlation Matrix (Linear Relationships)
| variable | temperature | max_temperature | min_temperature | humidity | daily_rainfall | wind_speed |
| --- | --- | --- | --- | --- | --- | --- |
| temperature | 1 | 0.8536 | 0.8758 | -0.4339 | -0.1216 | 0.1948 |
| max_temperature | 0.8536 | 1 | 0.5353 | -0.6233 | -0.3164 | -0.0811 |
| min_temperature | 0.8758 | 0.5353 | 1 | -0.0695 | 0.1071 | 0.4032 |
| humidity | -0.4339 | -0.6233 | -0.0695 | 1 | 0.5413 | 0.0181 |
| daily_rainfall | -0.1216 | -0.3164 | 0.1071 | 0.5413 | 1 | 0.2009 |
| wind_speed | 0.1948 | -0.0811 | 0.4032 | 0.0181 | 0.2009 | 1 |

### Spearman Correlation Matrix (Monotonic Rank Relationships)
| variable | temperature | max_temperature | min_temperature | humidity | daily_rainfall | wind_speed |
| --- | --- | --- | --- | --- | --- | --- |
| temperature | 1 | 0.8727 | 0.8603 | -0.4418 | 0.0759 | 0.2223 |
| max_temperature | 0.8727 | 1 | 0.5585 | -0.5901 | -0.1924 | -0.0154 |
| min_temperature | 0.8603 | 0.5585 | 1 | -0.1239 | 0.3625 | 0.401 |
| humidity | -0.4418 | -0.5901 | -0.1239 | 1 | 0.6488 | -0.0283 |
| daily_rainfall | 0.0759 | -0.1924 | 0.3625 | 0.6488 | 1 | 0.1859 |
| wind_speed | 0.2223 | -0.0154 | 0.401 | -0.0283 | 0.1859 | 1 |

### Key Statistical Takeaways
- **Humidity vs. Daily Rainfall (`Pearson r = +0.5413`, `Spearman rho = +0.6488`):** Moderate positive link—rainy days are consistently accompanied by higher atmospheric humidity.
- **Temperature vs. Humidity (`Pearson r = -0.4339`; `max_temperature` vs. `humidity r = -0.6233`):** Moderate negative link—peak daytime heat occurs under drier skies, whereas cloudy/humid days curb daytime warming.
- **Min Temperature vs. Wind Speed (`Pearson r = +0.4032`):** Moderate positive link driven by warm, breezy Southwest monsoon nights versus calm, cool winter nights.
- **Important Caution:** **Correlation does not establish causation.** Shared seasonal cycles (monsoon cloud cover, rain, and wind patterns) drive several of these co-movements simultaneously.

---

## 6. Machine Learning Evaluation

### Objective, Features, and Leakage Prevention
- **Target Variable:** `temperature` (daily average temperature in °C).
- **Target Leakage Prevention:** Same-day `max_temperature` and `min_temperature` were **excluded** because they are derived from the same 24 hourly temperature measurements as the target.
- **Selected Features (`7`):** `humidity`, `daily_rainfall`, `wind_speed`, circular wind components (`wind_dir_sin`, `wind_dir_cos`), and cyclical calendar month (`month_sin`, `month_cos`).
- **Chronological Split (`shuffle=False`):**
  - **Training set (`80%`):** `292` days (`2025-01-01` to `2025-10-19`)
  - **Testing set (`20%`):** `73` days (`2025-10-20` to `2025-12-31`)
  - `StandardScaler` inside the Linear Regression pipeline was fit strictly on `X_train`.

*Important clarification:* Because these models use same-day non-temperature atmospheric variables rather than lagged prior-day forecasts, they evaluate cross-variable temperature estimation on held-out dates—they are **not** advance multi-day weather forecasts.

### Model Comparison Table
| model | train_mae | train_rmse | train_r2 | test_mae | test_mse | test_rmse | test_r2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree Regressor | 0.5486 | 0.7366 | 0.8999 | 1.2165 | 2.1975 | 1.4824 | -0.0039 |
| Random Forest Regressor | 0.3524 | 0.4606 | 0.9609 | 1.1718 | 2.3254 | 1.5249 | -0.0624 |
| Linear Regression | 0.8915 | 1.0875 | 0.7818 | 1.6034 | 3.3561 | 1.832 | -0.5332 |

### Model Results & Visual Diagnostics

#### ML Chart 1: Actual vs. Predicted Daily Temperature (Test Holdout)
![Actual vs Predicted Temperature](../model_results/actual_vs_predicted_temperature.png)

- **What it shows:** Daily temperature predictions from all three models against actual values across `73` held-out days (`2025-10-20` to `2025-12-31`).
- **Main observation:** Decision Tree and Random Forest track the general cooling level closer (`MAE ~1.17–1.22 °C`) than Linear Regression (`MAE 1.60 °C`), though all models miss sharp November/December cooling dips.
- **Why it matters:** Shows visually how unseen late-year seasonal transitions challenge models trained only on Jan–Oct.

#### ML Chart 2: Model Performance Comparison (MAE, RMSE, R²)
![Model Performance Comparison](../model_results/model_performance_comparison.png)

- **What it shows:** Side-by-side comparison of Test MAE, Test RMSE, and Test R² Score across the three algorithms.
- **Main observation:** **Decision Tree Regressor** achieved the best Test RMSE (`1.4824 °C`) and highest Test R² (`-0.0039`), **Random Forest Regressor** achieved the lowest Test MAE (`1.1718 °C`), and **Linear Regression** performed worst (`Test RMSE = 1.8320 °C`, `Test R² = -0.5332`).
- **Why it matters:** Demonstrates why evaluating multiple metrics (MAE, RMSE, and R²) together prevents cherry-picking a single flattering score.

#### ML Chart 3: Prediction Residual Diagnostics
![Prediction Residuals](../model_results/prediction_residuals.png)

- **What it shows:** Daily prediction errors (`Actual - Predicted`) across the test window and the error distribution for the selected best-RMSE model.
- **Main observation:** Residuals swing between roughly `-2.6 °C` and `+3.0 °C` around a near-zero mean (`+0.10 °C` for Decision Tree), revealing systematic seasonal structure during November–December cooling.
- **Why it matters:** Confirms that remaining errors are not pure white noise—they stem from missing November–December training examples in a 1-year split.

### Honest Assessment & Forecasting Warning
- **Why Test R² is near or below zero despite ~1.2 °C MAE:** The training period (`2025-01-01` to `2025-10-19`) contains **zero November or December observations**, and the late-year test window has a relatively narrow temperature spread.
- **Mandatory Limitation Warning:** **Historical data from a single year (2025) does not establish reliable long-term or operational weather forecasting ability.**

---

## 7. Important Findings

### Measured Results (Directly Observed in 2025 Data)
1. Vijayawada recorded an annual mean temperature of `28.55 °C`, spanning `16.8 °C` (`2025-12-12`) to `41.2 °C` (`2025-05-13`).
2. Total 2025 rainfall reached `1207.7 mm` across `193` rainy days, with `October` (`293.5 mm`) as the wettest month and `January` (`0.0 mm`) as the driest.
3. Southwest monsoon (`Jun–Sep`) delivered `690.9 mm` across `98` rainy days and the highest seasonal winds (`10.78 km/h`), while Post-monsoon (`Oct–Dec`) added `330.3 mm` led by October's heavy rain and the year's peak wind (`24.48 km/h` on `2025-10-28`).
4. Humidity correlated positively with rainfall (`r = +0.5413`) and negatively with temperature (`r = -0.4339`).
5. Under a strict chronological 80/20 split without leakage, `Decision Tree Regressor` (`Test RMSE = 1.4824 °C`, `Test R² = -0.0039`) outperformed `Linear Regression` (`Test RMSE = 1.8320 °C`, `Test R² = -0.5332`).

### Interpretations (Plain-Language Meaning)
- Vijayawada experiences two distinct rain regimes: sustained Southwest monsoon rains (`Jun–Sep`) and intense Post-monsoon rainfall peaks in `October` before dry, cool winter weather arrives in `December–January`.
- Preserving statistical rainfall and wind outliers was essential—removing them would erase the exact storm and heavy-rain events that define monsoon risk.
- Machine learning performance must always be judged on chronological out-of-sample tests without target leakage; high training R² (`0.78–0.96`) does not guarantee generalization to unseen calendar months.

---

## 8. Conclusion

This project successfully delivered an end-to-end, reproducible weather analysis pipeline for Vijayawada (2025): collecting 8,760 verified hourly records, producing a validated 365-day dataset, generating descriptive and correlation analyses, building a single-graph-at-a-time interactive Tkinter dashboard, training three leakage-free regression models, and documenting every outcome transparently. Key takeaways include the strong seasonal rhythm across heat, humidity, monsoon rain, and wind, as well as the critical methodological lesson that **1-year datasets cannot support reliable long-term forecasting claims**.

---

## 9. Future Scope

1. **Multi-year historical data:** Expand collection to 5–10+ years from Open-Meteo so every month and season appears repeatedly across training and validation years.
2. **True future-day forecasting with lagged features:** Evaluate `t-1`, `t-3`, and `t-7` lagged temperature, humidity, and rainfall features to forecast next-day (`t+1`) or multi-day weather genuinely in advance.
3. **Additional models only when justified:** Test regularized linear models or gradient boosting only on multi-year rolling time-series cross-validation where benchmark baselines confirm real predictive skill.
4. **Additional atmospheric variables:** Incorporate surface pressure, solar radiation, cloud cover, and dew point temperature if available to better capture radiative cooling and storm transitions.
