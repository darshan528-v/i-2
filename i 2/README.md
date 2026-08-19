# Customer Atlas

A practical customer segmentation studio built with Python, Streamlit, scikit-learn, pandas, and Plotly.

## What it does

- Generates a realistic demo customer base so the app works immediately.
- Accepts a CSV with customer behavior fields.
- Standardizes five behavior signals and clusters customers with K-Means.
- Uses PCA to project the clusters into an interactive two-dimensional landscape.
- Profiles segment size, spend, order frequency, income, average order value, and site visits.
- Exports the selected segment as a CSV for downstream targeting.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## CSV format

The uploaded CSV must include these numeric columns:

- `annual_income`
- `total_spend`
- `purchase_frequency`
- `avg_order_value`
- `website_visits`

Optional columns such as `customer_id`, `age`, `tenure_years`, `channel`, and `favorite_category` are preserved and shown in exported segment data.

## How to use the analysis

1. Start with the demo data and compare 2 to 8 possible segment counts.
2. Look for groups that are both distinct in the landscape and interpretable in the profile table.
3. Use the segment explorer to turn a model output into a concrete audience hypothesis.
4. Validate the hypothesis with campaign response, retention, and qualitative customer research before activation.
