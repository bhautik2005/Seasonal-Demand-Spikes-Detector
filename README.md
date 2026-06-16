# Seasonal Demand Spike Detector 📈🚀

A professional machine-learning powered demand forecasting and spike detection system. This system processes raw monthly sales data, performs feature engineering, trains predictive XGBoost and Prophet models, forecasts future demand recursively, and detects anomaly demand spikes to inform procurement decision-making.

An interactive **Streamlit Dashboard** is included to visualize the historical sales, future forecasts with confidence bounds, and real-time alert logs.

---

## 🛠️ System Architecture & Workflow

The pipeline is split into modular stages within the `src/` directory:

```mermaid
graph TD
    A[Raw Data] -->|preprocessing.py| B[Cleaned Sales]
    B -->|features.py| C[Engineered Features]
    C -->|train.py| D[Trained Models]
    D -->|forecast.py| E[Future Forecasts]
    E -->|alerts.py| F[Procurement Alerts]
    B & E & F -->|app.py| G[Streamlit Dashboard]
```

1. **Preprocessing (`src/preprocessing.py`)**: Cleans and prepares raw sales records, outputting `cleaned_sales.csv`.
2. **Feature Engineering (`src/features.py`)**: Generates calendar indicators, cyclical monthly encodings (sine/cosine transformations), lag features (1, 3, and 6 months), rolling statistics (mean and standard deviation), and expanding trend lines.
3. **Model Training (`src/train.py`)**:
   - Performs hyperparameter tuning for an **XGBoost Regressor** via time-series cross-validation (`TimeSeriesSplit`).
   - Fits individual **Prophet models** for each category as statistical benchmarks.
4. **Recursive Forecasting (`src/forecast.py`)**: Performs multi-step recursive forecasting to project demand up to 12 months into the future.
5. **Alert Detection (`src/alerts.py`)**: Evaluates forecasted demand against historical baselines. Anomalous peaks (where forecasted demand > mean + 2.5 * std) trigger alerts categorized by Z-score severity.

---

## 📊 Model Evaluation Metrics

During the hyperparameter tuning phase of the training pipeline (`src/train.py`), the model performance is measured using `TimeSeriesSplit` cross-validation:

| Metric | Value | Description |
|---|---|---|
| **RMSE** (Root Mean Squared Error) | `104,664.55` | Measures average magnitude of prediction errors (penalizes larger errors). |
| **MAE** (Mean Absolute Error) | `61,841.49` | Measures average absolute prediction error. |
| **R² Score** (Coefficient of Determination) | `-1,043.68` | Shows variance explained by the model (highly negative due to evaluation on a time-series split with very limited history). |

---

## 🚀 Getting Started

### 1. Installation

Install all required Python dependencies:

```bash
pip install -r requirements.txt
```

### 2. Execution

To run the entire pipeline from scratch, run the scripts in sequence:

```bash
# 1. Clean sales data
python src/preprocessing.py

# 2. Extract features
python src/features.py

# 3. Train models
python src/train.py

# 4. Generate forecasts
python src/forecast.py

# 5. Extract alert spikes
python src/alerts.py
```

### 3. Launching the Dashboard

Start the interactive Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

---

## 📂 Output Files (`output_files/`)

All generated data exports are saved in the `output_files/` directory for downstream consumption:

- **`forecast.csv`**: Contains future projected demand, including upper and lower bounds for predictions, for all item types.
- **`alerts.csv`**: Lists identified future demand spikes, including forecasted totals, thresholds, Z-scores, and severity rankings (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`).

---

## 🖥️ Dashboard Gallery (`output_img/`)

Below are snapshots of the interactive **Seasonal Demand Spike Dashboard** showcasing features such as parameter sliders, multi-category selection, interactive Plotly charts, and downloadable CSV exports.

### 📊 Dashboard Home & Historical Sales View
Overview of historical sales trends with anomaly spikes highlighted in red.
![Dashboard Home](output_img/Screenshot%202026-06-16%20183331.png)

### 📈 Future Forecast Projections
Interactive forecasts with shaded prediction confidence intervals (upper/lower bounds).
![Future Forecast View](output_img/Screenshot%202026-06-16%20183345.png)

### 🚨 Dynamic Procurement Alerts
High-demand alerts table automatically sorted and classified by Z-score severity.
![Procurement Alerts Table](output_img/Screenshot%202026-06-16%20183353.png)

### 🛠️ Interactive Sidebar Controls
Customizable category filters and dynamic Z-score spike threshold sliders.
![Sidebar Controls](output_img/Screenshot%202026-06-16%20183450.png)

### 📥 Instant Data Exports
Direct-to-browser csv downloads for downstream logistics analysis.
![Data Exports View](output_img/Screenshot%202026-06-16%20183507.png)

### 🔍 Expanded Visual Analysis
Zoom-in capability on critical peaks (e.g. Dunnage, Ref, Str Supplies).
![Expanded Visual Analysis](output_img/Screenshot%202026-06-16%20183523.png)
