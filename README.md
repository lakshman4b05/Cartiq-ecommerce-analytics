# 🛒 CartIQ — E-Commerce Intelligence Platform

A creative, resume-grade e-commerce analytics dashboard built with **Python**, **Streamlit**, and **Plotly**. Goes beyond basic charts — includes ML-powered customer segmentation, cohort retention, CLV prediction, and funnel drop-off analysis.

---

## 🚀 Modules

### 💰 Revenue Command Center
- Monthly revenue trends with MoM growth overlay
- Quarterly actual vs target comparison
- Revenue & margin by category (treemap + bar)
- Day-of-week revenue heatmap
- Top 20 most profitable products
- Discount impact analysis on revenue & profit

### 👥 Customer DNA
- **RFM Segmentation** via KMeans clustering (Champions, Loyal, At-Risk, Lost)
- **3D RFM Scatter Plot** — interactive cluster visualization
- **Cohort Retention Heatmap** — month-over-month retention matrix
- **Customer Lifetime Value (CLV)** prediction using Gradient Boosting
- Per-segment revenue & recency distribution

### 📦 Product Intelligence
- Top 15 products by revenue with margin color-coding
- Category price vs revenue bubble chart
- **Dead Stock Detector** — auto-flags underperforming products
- Product performance scatter map (orders vs revenue vs return rate)
- Rating distribution by category (violin plots)

### 🎯 Funnel & Acquisition
- Full conversion funnel (Views → Cart → Checkout → Purchase)
- Drop-off rate per funnel stage
- Conversion rates by category
- Acquisition channel revenue & efficiency analysis
- New vs Repeat customer revenue split

### 🗺️ Geo Analytics
- Revenue by region and state
- Region → State sunburst chart
- Device & channel mix by region (stacked bars)

### 📊 Data Explorer
- Custom chart builder (7 chart types)
- Editable data table
- CSV export

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Streamlit | Web app framework |
| Plotly | Interactive visualizations |
| scikit-learn | KMeans clustering, Gradient Boosting CLV |
| pandas / numpy | Data processing |

---

## ⚙️ Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open browser at `http://localhost:8501`

---

## 📁 Project Structure

```
CartIQ/
├── app.py            # Main application
├── requirements.txt  # Dependencies
└── README.md
```

---

Built by [Lakshman](https://github.com/lakshman4b05)
