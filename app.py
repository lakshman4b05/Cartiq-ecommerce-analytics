import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
import warnings
from datetime import datetime, timedelta
import time
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CartIQ — E-Commerce Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .hero-banner {
        background: linear-gradient(135deg, #0a0a0a, #1a0a2e, #0a1a0a);
        padding: 2.5rem 2rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 1.5rem;
        border: 1px solid #00ff88;
        box-shadow: 0 0 40px rgba(0,255,136,0.15);
    }
    .hero-banner h1 {
        color: #00ff88;
        font-size: 3rem;
        font-weight: 800;
        letter-spacing: 3px;
        margin: 0;
        text-shadow: 0 0 20px rgba(0,255,136,0.5);
    }
    .hero-banner p { color: #88ffcc; font-size: 1rem; margin-top: 0.5rem; }

    .insight-card {
        background: linear-gradient(135deg, #0d1f0d, #0d1117);
        border-left: 4px solid #00ff88;
        border-radius: 8px;
        padding: 1rem 1.5rem;
        margin: 0.4rem 0;
        color: #e0e0e0;
    }
    .section-title {
        color: #00ff88;
        font-size: 1.2rem;
        font-weight: 700;
        letter-spacing: 1px;
        border-bottom: 1px solid #1a3a1a;
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        font-weight: 800 !important;
        color: #00ff88 !important;
    }
    div[data-testid="stMetricLabel"] { font-size: 0.8rem !important; color: #888 !important; }

    .stButton > button {
        background: linear-gradient(135deg, #003322, #006644);
        color: #00ff88;
        border: 1px solid #00ff88;
        border-radius: 10px;
        padding: 0.65rem 1.5rem;
        font-weight: 700;
        width: 100%;
        letter-spacing: 1px;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: #00ff88;
        color: #000;
        box-shadow: 0 4px 20px rgba(0,255,136,0.4);
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for key in ["ecom_df", "rfm_df"]:
    if key not in st.session_state:
        st.session_state[key] = None
if "page" not in st.session_state:
    st.session_state.page = "home"

# ─────────────────────────────────────────────
# SYNTHETIC DATA GENERATOR
# ─────────────────────────────────────────────
def generate_ecom_data():
    np.random.seed(42)
    n_customers = 800
    n_orders    = 5000

    categories = ["Electronics", "Fashion", "Home & Living", "Beauty", "Sports", "Books", "Toys", "Food"]
    products = {
        "Electronics":   ["Wireless Earbuds","Smart Watch","Phone Case","USB Hub","Webcam","Keyboard","Monitor Stand"],
        "Fashion":       ["Running Shoes","Denim Jacket","Sunglasses","Leather Wallet","Cap","Hoodie","Sneakers"],
        "Home & Living": ["Scented Candle","Plant Pot","Wall Clock","Throw Pillow","Desk Lamp","Storage Box"],
        "Beauty":        ["Face Serum","Lip Gloss","Moisturizer","Eyeshadow Palette","Hair Mask","Perfume"],
        "Sports":        ["Yoga Mat","Resistance Bands","Water Bottle","Gym Gloves","Jump Rope","Foam Roller"],
        "Books":         ["Self-Help Guide","Python Cookbook","Design Thinking","Business Strategy","Novel"],
        "Toys":          ["LEGO Set","Board Game","Puzzle","Action Figure","Remote Car"],
        "Food":          ["Protein Bar","Green Tea","Coffee Blend","Granola","Dark Chocolate"],
    }
    price_range = {
        "Electronics":(25,299),"Fashion":(15,150),"Home & Living":(8,80),
        "Beauty":(10,85),"Sports":(8,60),"Books":(10,40),"Toys":(12,90),"Food":(5,35),
    }
    regions = ["North","South","East","West","Central"]
    states  = {
        "North":["New York","Pennsylvania","New Jersey"],
        "South":["Texas","Florida","Georgia"],
        "East": ["Massachusetts","Virginia","Maryland"],
        "West": ["California","Washington","Colorado"],
        "Central":["Illinois","Ohio","Michigan"],
    }
    channels = ["Organic Search","Paid Ads","Social Media","Email","Direct","Referral"]
    devices  = ["Mobile","Desktop","Tablet"]
    statuses = ["Completed","Completed","Completed","Completed","Returned","Cancelled"]

    customers = []
    for i in range(n_customers):
        reg  = np.random.choice(regions)
        join = datetime(2022,1,1) + timedelta(days=np.random.randint(0,730))
        customers.append({
            "CustomerID": f"C{10000+i}",
            "Region":     reg,
            "State":      np.random.choice(states[reg]),
            "Channel":    np.random.choice(channels, p=[0.25,0.20,0.20,0.15,0.12,0.08]),
            "Device":     np.random.choice(devices,  p=[0.55,0.35,0.10]),
            "JoinDate":   join.strftime("%Y-%m-%d"),
            "Age":        np.random.randint(18,65),
            "Gender":     np.random.choice(["Male","Female"]),
        })
    cust_df = pd.DataFrame(customers)

    orders = []
    for i in range(n_orders):
        cat   = np.random.choice(categories)
        prod  = np.random.choice(products[cat])
        pmin,pmax = price_range[cat]
        price = round(np.random.uniform(pmin,pmax),2)
        qty   = int(np.random.choice([1,1,1,2,2,3],p=[0.45,0.25,0.15,0.08,0.05,0.02]))
        disc  = round(np.random.choice([0,0,0,5,10,15,20],p=[0.40,0.20,0.15,0.10,0.08,0.04,0.03])/100,2)
        revenue = round(price*qty*(1-disc),2)
        cost    = round(revenue*np.random.uniform(0.35,0.65),2)
        profit  = round(revenue-cost,2)
        cust_id = np.random.choice(cust_df["CustomerID"])
        order_date = datetime(2023,1,1) + timedelta(days=np.random.randint(0,540))
        status = np.random.choice(statuses)
        views    = int(np.random.uniform(100,5000))
        add_cart = int(views*np.random.uniform(0.15,0.40))
        checkout = int(add_cart*np.random.uniform(0.30,0.70))
        purchase = int(checkout*np.random.uniform(0.50,0.90))
        orders.append({
            "OrderID":     f"ORD{100000+i}",
            "CustomerID":  cust_id,
            "OrderDate":   order_date.strftime("%Y-%m-%d"),
            "Category":    cat,
            "Product":     prod,
            "Price":       price,
            "Quantity":    qty,
            "Discount":    disc,
            "Revenue":     revenue,
            "Cost":        cost,
            "Profit":      profit,
            "Status":      status,
            "Views":       views,
            "AddToCart":   add_cart,
            "Checkout":    checkout,
            "Purchase":    purchase,
            "Rating":      round(np.random.uniform(2.5,5.0),1),
            "DeliveryDays":np.random.randint(1,14),
        })

    orders_df = pd.DataFrame(orders)
    orders_df["OrderDate"] = pd.to_datetime(orders_df["OrderDate"])
    orders_df["Month"]     = orders_df["OrderDate"].dt.to_period("M").astype(str)
    orders_df["Quarter"]   = orders_df["OrderDate"].dt.to_period("Q").astype(str)
    orders_df["DayOfWeek"] = orders_df["OrderDate"].dt.day_name()
    orders_df = orders_df.merge(
        cust_df[["CustomerID","Region","State","Channel","Device","Age","Gender"]],
        on="CustomerID", how="left"
    )
    return orders_df


# ─────────────────────────────────────────────
# RFM + KMeans SEGMENTATION
# ─────────────────────────────────────────────
def compute_rfm(df):
    snapshot  = df["OrderDate"].max() + timedelta(days=1)
    completed = df[df["Status"] == "Completed"]
    rfm = completed.groupby("CustomerID").agg(
        Recency   =("OrderDate", lambda x: (snapshot-x.max()).days),
        Frequency =("OrderID",   "count"),
        Monetary  =("Revenue",   "sum"),
    ).reset_index()
    rfm["Monetary"] = rfm["Monetary"].round(2)

    scaler = StandardScaler()
    X  = scaler.fit_transform(rfm[["Recency","Frequency","Monetary"]])
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm["Cluster"] = km.fit_predict(X)

    means = rfm.groupby("Cluster")["Monetary"].mean().sort_values(ascending=False)
    label_map = {}
    for i,cid in enumerate(means.index):
        label_map[cid] = ["Champions 🏆","Loyal 💚","At-Risk ⚠️","Lost 😴"][i]
    rfm["Segment"] = rfm["Cluster"].map(label_map)

    # CLV prediction
    Xt = rfm[["Recency","Frequency"]]
    yt = rfm["Monetary"]
    Xtr,Xte,ytr,yte = train_test_split(Xt,yt,test_size=0.2,random_state=42)
    model = GradientBoostingRegressor(n_estimators=100,max_depth=4,random_state=42)
    model.fit(Xtr,ytr)
    rfm["PredictedCLV"] = model.predict(Xt).round(2)
    return rfm


# ─────────────────────────────────────────────
# COHORT RETENTION
# ─────────────────────────────────────────────
def compute_cohort(df):
    comp = df[df["Status"]=="Completed"].copy()
    comp["CohortMonth"] = comp.groupby("CustomerID")["OrderDate"].transform("min").dt.to_period("M")
    comp["OrderPeriod"]  = comp["OrderDate"].dt.to_period("M")
    comp["CohortIndex"]  = (comp["OrderPeriod"]-comp["CohortMonth"]).apply(lambda x: x.n)
    pivot = comp.groupby(["CohortMonth","CohortIndex"])["CustomerID"].nunique().unstack()
    retention = pivot.divide(pivot.iloc[:,0],axis=0).round(3)*100
    return retention


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
def render_sidebar(df=None):
    with st.sidebar:
        st.markdown("""
        <div style="background:linear-gradient(135deg,#0a1a0a,#003322);
                    border:1px solid #00ff88;border-radius:12px;
                    padding:1rem;text-align:center;margin-bottom:1rem;">
            <h2 style="color:#00ff88;margin:0;font-size:1.3rem;">🛒 CartIQ</h2>
            <p style="color:#88ffcc;font-size:0.75rem;margin:0.2rem 0 0 0;">E-Commerce Intelligence</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🧭 Navigation")
        pages = [
            ("🏠","Home","home"),("💰","Revenue Hub","revenue"),
            ("👥","Customer DNA","customers"),("📦","Product Intel","products"),
            ("🎯","Funnel & CLV","funnel"),("🗺️","Geo Analytics","geo"),
            ("📊","Data Explorer","explorer"),
        ]
        for icon,label,key in pages:
            if st.button(f"{icon} {label}", use_container_width=True, key=f"nav_{key}"):
                st.session_state.page = key
                st.rerun()

        if df is not None:
            st.markdown("---")
            st.markdown("### 🎛️ Filters")
            cats = ["All"]+sorted(df["Category"].dropna().unique().tolist())
            st.session_state["f_cat"] = st.selectbox("Category",cats,key="sb_cat")
            regs = ["All"]+sorted(df["Region"].dropna().unique().tolist())
            st.session_state["f_reg"] = st.selectbox("Region",regs,key="sb_reg")
            stts = ["All"]+sorted(df["Status"].dropna().unique().tolist())
            st.session_state["f_status"] = st.selectbox("Order Status",stts,key="sb_status")

        st.markdown("---")
        if st.button("🔄 Change Dataset", use_container_width=True, key="reset_data"):
            st.session_state.ecom_df = None
            st.session_state.page    = "home"
            st.rerun()
        st.markdown("""
        <div style="text-align:center;color:#555;font-size:0.72rem;">
            CartIQ v1.0 · Streamlit + Plotly + sklearn
        </div>""", unsafe_allow_html=True)


def apply_filters(df):
    fdf = df.copy()
    cat = st.session_state.get("f_cat","All")
    reg = st.session_state.get("f_reg","All")
    sts = st.session_state.get("f_status","All")
    if cat != "All": fdf = fdf[fdf["Category"]==cat]
    if reg != "All": fdf = fdf[fdf["Region"]==reg]
    if sts != "All": fdf = fdf[fdf["Status"]==sts]
    return fdf


# ─────────────────────────────────────────────
# PAGE: HOME
# ─────────────────────────────────────────────
def show_home(df):
    st.markdown("""
    <div class="hero-banner">
        <h1>🛒 CartIQ</h1>
        <p>E-Commerce Intelligence Platform · Revenue · Customers · Products · Funnel · Geo</p>
        <p style="color:#555;font-size:0.85rem;">Intermediate → Advanced · Resume-Grade Analytics</p>
    </div>
    """, unsafe_allow_html=True)

    # Live snapshot
    completed = df[df["Status"]=="Completed"]
    k1,k2,k3,k4,k5 = st.columns(5)
    with k1: st.metric("💵 Total Revenue",  f"${completed['Revenue'].sum():,.0f}")
    with k2: st.metric("🛒 Total Orders",   f"{len(completed):,}")
    with k3: st.metric("👥 Customers",      f"{completed['CustomerID'].nunique():,}")
    with k4: st.metric("🎯 Avg Order Value",f"${completed['Revenue'].mean():,.1f}")
    with k5: st.metric("📊 Profit Margin",  f"{completed['Profit'].sum()/completed['Revenue'].sum()*100:.1f}%")

    st.markdown("---")
    st.markdown("### 🚀 Analytics Modules")

    r1c1,r1c2,r1c3 = st.columns(3)
    r2c1,r2c2,r2c3 = st.columns(3)
    cards = [
        ("💰","Revenue Hub",   "revenue","#00ff88","MoM growth, daily trends, target vs actual, category & profit margins"),
        ("👥","Customer DNA",  "customers","#7c4dff","RFM segmentation via KMeans, cohort retention heatmap & CLV prediction"),
        ("📦","Product Intel", "products","#ff6d00","Top sellers, dead stock detector, price elasticity & rating analysis"),
        ("🎯","Funnel & CLV",  "funnel","#00d4ff","Conversion funnel drop-off, CLV prediction & acquisition channel ROI"),
        ("🗺️","Geo Analytics", "geo","#e040fb","Revenue by region & state, geographic heatmap & channel mix by region"),
        ("📊","Data Explorer", "explorer","#ffd740","Custom chart builder, full dataset view & CSV export"),
    ]
    for col,(icon,title,key,color,desc) in zip([r1c1,r1c2,r1c3,r2c1,r2c2,r2c3],cards):
        with col:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#0d1117,#161b22);
                        border:1px solid {color}44;border-radius:14px;
                        padding:1.5rem;text-align:center;margin-bottom:0.5rem;">
                <div style="font-size:2.5rem;">{icon}</div>
                <h3 style="color:{color};margin:0.4rem 0;font-size:1rem;">{title}</h3>
                <p style="color:#888;font-size:0.78rem;margin:0;">{desc}</p>
            </div>""", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button(f"Open {title}", key=f"home_{key}"):
                st.session_state.page = key
                st.rerun()


# ─────────────────────────────────────────────
# PAGE: REVENUE HUB
# ─────────────────────────────────────────────
def show_revenue(df):
    st.markdown('<p class="section-title">💰 Revenue Command Center</p>', unsafe_allow_html=True)
    fdf = apply_filters(df)
    completed = fdf[fdf["Status"]=="Completed"]
    if completed.empty:
        st.warning("No completed orders match current filters.")
        return

    total_rev  = completed["Revenue"].sum()
    total_prof = completed["Profit"].sum()
    total_ord  = len(completed)
    aov        = total_rev/total_ord if total_ord else 0
    margin     = total_prof/total_rev*100 if total_rev else 0

    k1,k2,k3,k4,k5,k6 = st.columns(6)
    with k1: st.metric("💵 Revenue",   f"${total_rev:,.0f}")
    with k2: st.metric("📈 Profit",    f"${total_prof:,.0f}")
    with k3: st.metric("🛒 Orders",    f"{total_ord:,}")
    with k4: st.metric("🎯 AOV",       f"${aov:,.1f}")
    with k5: st.metric("📊 Margin",    f"{margin:.1f}%")
    with k6: st.metric("👥 Customers", f"{completed['CustomerID'].nunique():,}")

    st.markdown("---")
    t1,t2,t3,t4 = st.tabs(["📅 Trends","🗂️ Category","📆 Time Patterns","💹 Profit Analysis"])

    with t1:
        col1,col2 = st.columns(2)
        with col1:
            monthly = completed.groupby("Month").agg(
                Revenue=("Revenue","sum"), Orders=("OrderID","count")
            ).reset_index()
            monthly["MoM Growth"] = monthly["Revenue"].pct_change()*100
            fig = make_subplots(specs=[[{"secondary_y":True}]])
            fig.add_trace(go.Bar(x=monthly["Month"],y=monthly["Revenue"],
                                  name="Revenue",marker_color="#00ff88",opacity=0.8),secondary_y=False)
            fig.add_trace(go.Scatter(x=monthly["Month"],y=monthly["MoM Growth"],
                                      name="MoM %",line=dict(color="#ffd740",width=2),mode="lines+markers"),
                          secondary_y=True)
            fig.update_layout(template="plotly_dark",title="Monthly Revenue & MoM Growth",
                               plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                               font_color="#e0e0e0",height=380,legend=dict(orientation="h"))
            st.plotly_chart(fig,use_container_width=True)

        with col2:
            quarterly = completed.groupby("Quarter")["Revenue"].sum().reset_index()
            target    = quarterly["Revenue"].mean()*1.15
            quarterly["Target"] = target
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(x=quarterly["Quarter"],y=quarterly["Revenue"],name="Actual",marker_color="#00ff88"))
            fig2.add_trace(go.Scatter(x=quarterly["Quarter"],y=quarterly["Target"],
                                       name="Target",line=dict(color="#ff4444",dash="dash",width=2)))
            fig2.update_layout(template="plotly_dark",title="Quarterly Revenue vs Target",
                                plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=380)
            st.plotly_chart(fig2,use_container_width=True)

    with t2:
        col1,col2 = st.columns(2)
        with col1:
            cat_rev = completed.groupby("Category").agg(
                Revenue=("Revenue","sum"),Profit=("Profit","sum"),Orders=("OrderID","count")
            ).reset_index().sort_values("Revenue",ascending=False)
            cat_rev["Margin %"] = (cat_rev["Profit"]/cat_rev["Revenue"]*100).round(1)
            fig3 = px.bar(cat_rev,x="Category",y="Revenue",color="Margin %",
                           color_continuous_scale="RdYlGn",title="Revenue & Margin by Category",
                           template="plotly_dark")
            fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=380)
            st.plotly_chart(fig3,use_container_width=True)

        with col2:
            fig4 = px.treemap(cat_rev,path=["Category"],values="Revenue",
                               color="Margin %",color_continuous_scale="RdYlGn",
                               title="Revenue Treemap by Category",template="plotly_dark")
            fig4.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=380)
            st.plotly_chart(fig4,use_container_width=True)

    with t3:
        col1,col2 = st.columns(2)
        dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        with col1:
            dow = completed.groupby("DayOfWeek")["Revenue"].sum().reset_index()
            dow["DayOfWeek"] = pd.Categorical(dow["DayOfWeek"],categories=dow_order,ordered=True)
            dow = dow.sort_values("DayOfWeek")
            fig5 = px.bar(dow,x="DayOfWeek",y="Revenue",title="Revenue by Day of Week",
                           template="plotly_dark",color="Revenue",color_continuous_scale="Greens")
            fig5.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=350,showlegend=False)
            st.plotly_chart(fig5,use_container_width=True)

        with col2:
            heatmap_data  = completed.groupby(["DayOfWeek","Month"])["Revenue"].sum().reset_index()
            heatmap_pivot = heatmap_data.pivot(index="DayOfWeek",columns="Month",values="Revenue").fillna(0)
            heatmap_pivot = heatmap_pivot.reindex([d for d in dow_order if d in heatmap_pivot.index])
            fig6 = px.imshow(heatmap_pivot,color_continuous_scale="Greens",
                              title="Revenue Heatmap (Day × Month)",template="plotly_dark",aspect="auto")
            fig6.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=350)
            st.plotly_chart(fig6,use_container_width=True)

    with t4:
        col1,col2 = st.columns(2)
        with col1:
            prod_prof = completed.groupby("Product").agg(
                Revenue=("Revenue","sum"),Profit=("Profit","sum")
            ).reset_index()
            prod_prof["Margin"] = (prod_prof["Profit"]/prod_prof["Revenue"]*100).round(1)
            top20 = prod_prof.nlargest(20,"Profit")
            fig7 = px.bar(top20,x="Profit",y="Product",orientation="h",
                           color="Margin",color_continuous_scale="RdYlGn",
                           title="Top 20 Most Profitable Products",template="plotly_dark")
            fig7.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=480,yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig7,use_container_width=True)

        with col2:
            disc_prof = completed.copy()
            disc_prof["DiscountBand"] = pd.cut(disc_prof["Discount"],
                                                bins=[-0.01,0,0.05,0.10,0.15,0.25],
                                                labels=["No Discount","1-5%","6-10%","11-15%","16%+"])
            dp = disc_prof.groupby("DiscountBand").agg(
                Revenue=("Revenue","sum"),Profit=("Profit","sum")
            ).reset_index()
            dp["Margin"] = (dp["Profit"]/dp["Revenue"]*100).round(1)
            fig8 = px.bar(dp,x="DiscountBand",y=["Revenue","Profit"],barmode="group",
                           title="Discount Impact on Revenue & Profit",template="plotly_dark",
                           color_discrete_map={"Revenue":"#00ff88","Profit":"#7c4dff"})
            fig8.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=480)
            st.plotly_chart(fig8,use_container_width=True)

    show_insights(fdf)


# ─────────────────────────────────────────────
# PAGE: CUSTOMER DNA
# ─────────────────────────────────────────────
def show_customers(df):
    st.markdown('<p class="section-title">👥 Customer DNA — Segmentation & Retention</p>', unsafe_allow_html=True)
    fdf = apply_filters(df)

    with st.spinner("🔬 Running RFM Analysis + KMeans Clustering..."):
        rfm = compute_rfm(fdf)
    st.session_state.rfm_df = rfm

    seg_colors = {"Champions 🏆":"#ffd700","Loyal 💚":"#00ff88","At-Risk ⚠️":"#ff9800","Lost 😴":"#ff4444"}
    seg_summary = rfm.groupby("Segment").agg(
        Customers=("CustomerID","count"),
        Avg_Monetary=("Monetary","mean"),
        Avg_CLV=("PredictedCLV","mean"),
    ).reset_index().round(1)

    sc = st.columns(4)
    for col,(_,row) in zip(sc,seg_summary.iterrows()):
        clr = seg_colors.get(row["Segment"],"#aaa")
        with col:
            st.markdown(f"""
            <div style="background:#0d1117;border:2px solid {clr};border-radius:12px;
                        padding:1rem;text-align:center;">
                <p style="color:{clr};font-size:1rem;font-weight:700;margin:0;">{row['Segment']}</p>
                <h2 style="color:{clr};margin:0.3rem 0;">{int(row['Customers'])}</h2>
                <p style="color:#888;font-size:0.75rem;margin:0;">customers</p>
                <hr style="border-color:{clr}44;margin:0.5rem 0;">
                <p style="color:#aaa;font-size:0.75rem;margin:0;">
                    Avg Revenue: ${row['Avg_Monetary']:,.0f}<br>
                    Avg CLV: ${row['Avg_CLV']:,.0f}
                </p>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    t1,t2,t3,t4 = st.tabs(["🎯 RFM Segments","🔄 Cohort Retention","💎 CLV Analysis","📋 Customer Table"])

    with t1:
        col1,col2 = st.columns(2)
        with col1:
            fig = px.scatter_3d(rfm,x="Recency",y="Frequency",z="Monetary",color="Segment",
                                 title="RFM 3D Scatter",template="plotly_dark",opacity=0.7,
                                 color_discrete_map=seg_colors)
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                               font_color="#e0e0e0",height=450)
            st.plotly_chart(fig,use_container_width=True)

        with col2:
            seg_pie = rfm["Segment"].value_counts().reset_index()
            seg_pie.columns = ["Segment","Count"]
            fig2 = px.pie(seg_pie,names="Segment",values="Count",
                           title="Customer Segment Distribution",template="plotly_dark",
                           color="Segment",color_discrete_map=seg_colors)
            fig2.update_traces(textposition="inside",textinfo="percent+label")
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=450)
            st.plotly_chart(fig2,use_container_width=True)

        col3,col4 = st.columns(2)
        with col3:
            fig3 = px.box(rfm,x="Segment",y="Monetary",color="Segment",
                           title="Revenue Distribution by Segment",template="plotly_dark",
                           color_discrete_map=seg_colors)
            fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=350,showlegend=False)
            st.plotly_chart(fig3,use_container_width=True)

        with col4:
            fig4 = px.box(rfm,x="Segment",y="Recency",color="Segment",
                           title="Recency Distribution by Segment",template="plotly_dark",
                           color_discrete_map=seg_colors)
            fig4.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=350,showlegend=False)
            st.plotly_chart(fig4,use_container_width=True)

    with t2:
        st.caption("Each row = customers who first purchased in that month. Values = % still active in subsequent months.")
        try:
            cohort = compute_cohort(fdf)
            cohort_display = cohort.iloc[-12:,:12]
            fig_coh = px.imshow(cohort_display,text_auto=".0f",
                                 color_continuous_scale="Greens",
                                 title="Cohort Retention Matrix (%)",template="plotly_dark",
                                 labels=dict(x="Months Since First Purchase",y="Cohort Month",color="Retention %"))
            fig_coh.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e0e0e0",height=480)
            st.plotly_chart(fig_coh,use_container_width=True)
        except Exception as e:
            st.error(f"Cohort error: {e}")

    with t3:
        col1,col2 = st.columns(2)
        with col1:
            fig_clv = px.histogram(rfm,x="PredictedCLV",nbins=30,color="Segment",
                                    title="CLV Distribution by Segment",template="plotly_dark",
                                    color_discrete_map=seg_colors,barmode="overlay",opacity=0.75)
            fig_clv.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e0e0e0",height=380)
            st.plotly_chart(fig_clv,use_container_width=True)

        with col2:
            top_clv = rfm.nlargest(20,"PredictedCLV")
            fig_top = px.bar(top_clv,x="CustomerID",y="PredictedCLV",color="Segment",
                              title="Top 20 Customers by Predicted CLV",template="plotly_dark",
                              color_discrete_map=seg_colors)
            fig_top.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e0e0e0",height=380,xaxis_tickangle=-45)
            st.plotly_chart(fig_top,use_container_width=True)

    with t4:
        st.dataframe(
            rfm[["CustomerID","Recency","Frequency","Monetary","Segment","PredictedCLV"]]
            .sort_values("PredictedCLV",ascending=False)
            .style.background_gradient(subset=["Monetary","PredictedCLV"],cmap="Greens"),
            use_container_width=True,height=450
        )
        st.download_button("⬇️ Export Segments CSV",data=rfm.to_csv(index=False),
                           file_name="customer_segments.csv",mime="text/csv")


# ─────────────────────────────────────────────
# PAGE: PRODUCT INTELLIGENCE
# ─────────────────────────────────────────────
def show_products(df):
    st.markdown('<p class="section-title">📦 Product Intelligence Engine</p>', unsafe_allow_html=True)
    fdf = apply_filters(df)
    completed = fdf[fdf["Status"]=="Completed"]

    t1,t2,t3 = st.tabs(["🏆 Top Performers","💀 Dead Stock Detector","⭐ Rating Intelligence"])

    with t1:
        col1,col2 = st.columns(2)
        with col1:
            prod_perf = completed.groupby("Product").agg(
                Revenue=("Revenue","sum"),Profit=("Profit","sum"),Orders=("OrderID","count")
            ).reset_index().nlargest(15,"Revenue")
            prod_perf["Margin"] = (prod_perf["Profit"]/prod_perf["Revenue"]*100).round(1)
            fig = px.bar(prod_perf,x="Revenue",y="Product",orientation="h",
                          color="Margin",color_continuous_scale="RdYlGn",
                          title="Top 15 Products by Revenue",template="plotly_dark")
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                               font_color="#e0e0e0",height=480,yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig,use_container_width=True)

        with col2:
            cat_perf = completed.groupby("Category").agg(
                Revenue=("Revenue","sum"),Orders=("OrderID","count"),
                AvgPrice=("Price","mean"),AvgRating=("Rating","mean")
            ).reset_index()
            fig2 = px.scatter(cat_perf,x="AvgPrice",y="Revenue",size="Orders",
                               color="AvgRating",hover_name="Category",
                               title="Category: Price vs Revenue",template="plotly_dark",
                               color_continuous_scale="RdYlGn",size_max=60)
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=480)
            st.plotly_chart(fig2,use_container_width=True)

        prod_trend = completed.groupby(["Month","Category"])["Revenue"].sum().reset_index()
        fig3 = px.line(prod_trend,x="Month",y="Revenue",color="Category",
                        title="Category Revenue Trend Over Time",template="plotly_dark",
                        color_discrete_sequence=px.colors.qualitative.Set2)
        fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#e0e0e0",height=380)
        st.plotly_chart(fig3,use_container_width=True)

    with t2:
        all_prods = fdf.groupby("Product").agg(
            TotalOrders=("OrderID","count"),Revenue=("Revenue","sum"),
            ReturnRate=("Status",lambda x:(x=="Returned").sum()/len(x)*100),
            AvgRating=("Rating","mean"),AvgDiscount=("Discount","mean"),
        ).reset_index().round(2)
        thr_ord = all_prods["TotalOrders"].quantile(0.25)
        thr_rev = all_prods["Revenue"].quantile(0.25)
        dead = all_prods[(all_prods["TotalOrders"]<=thr_ord)&(all_prods["Revenue"]<=thr_rev)].sort_values("Revenue")

        col1,col2 = st.columns(2)
        with col1:
            st.markdown(f"**⚠️ {len(dead)} products flagged as dead stock**")
            st.dataframe(dead.head(20).style.background_gradient(subset=["ReturnRate"],cmap="Reds"),
                         use_container_width=True,height=380)
        with col2:
            fig_ds = px.scatter(all_prods,x="TotalOrders",y="Revenue",color="ReturnRate",
                                 size="AvgDiscount",hover_name="Product",
                                 title="Product Performance Map",template="plotly_dark",
                                 color_continuous_scale="RdYlGn_r",size_max=30)
            fig_ds.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                  font_color="#e0e0e0",height=400)
            st.plotly_chart(fig_ds,use_container_width=True)

    with t3:
        col1,col2 = st.columns(2)
        with col1:
            rating_cat = fdf.groupby("Category")["Rating"].agg(["mean","count"]).reset_index()
            rating_cat.columns = ["Category","Avg Rating","Reviews"]
            rating_cat = rating_cat.sort_values("Avg Rating",ascending=False)
            fig_rat = px.bar(rating_cat,x="Category",y="Avg Rating",color="Avg Rating",
                              color_continuous_scale="RdYlGn",title="Avg Rating by Category",
                              template="plotly_dark",text="Avg Rating")
            fig_rat.update_traces(texttemplate="%{text:.2f}",textposition="outside")
            fig_rat.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e0e0e0",height=380,showlegend=False,
                                   yaxis=dict(range=[0,5.5]))
            st.plotly_chart(fig_rat,use_container_width=True)

        with col2:
            fig_v = px.violin(fdf,x="Category",y="Rating",box=True,points="outliers",
                               title="Rating Distribution by Category",template="plotly_dark",
                               color="Category",color_discrete_sequence=px.colors.qualitative.Set2)
            fig_v.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                 font_color="#e0e0e0",height=380,showlegend=False)
            st.plotly_chart(fig_v,use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: FUNNEL & CLV
# ─────────────────────────────────────────────
def show_funnel(df):
    st.markdown('<p class="section-title">🎯 Conversion Funnel & Acquisition Intelligence</p>', unsafe_allow_html=True)
    fdf = apply_filters(df)
    completed = fdf[fdf["Status"]=="Completed"]

    t1,t2,t3 = st.tabs(["🔽 Conversion Funnel","📣 Acquisition Channels","🔁 Repeat vs New"])

    with t1:
        col1,col2 = st.columns(2)
        with col1:
            funnel_vals   = [fdf["Views"].sum(),fdf["AddToCart"].sum(),fdf["Checkout"].sum(),fdf["Purchase"].sum()]
            funnel_labels = ["👁️ Views","🛒 Add to Cart","💳 Checkout","✅ Purchase"]
            fig_funnel = go.Figure(go.Funnel(
                y=funnel_labels,x=funnel_vals,
                textinfo="value+percent initial",
                marker=dict(color=["#00ff88","#00cc66","#009944","#006622"]),
                connector=dict(line=dict(color="#333",width=2)),
            ))
            fig_funnel.update_layout(template="plotly_dark",title="Conversion Funnel",
                                      plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                      font_color="#e0e0e0",height=420)
            st.plotly_chart(fig_funnel,use_container_width=True)

        with col2:
            cat_funnel = fdf.groupby("Category").agg(
                Views=("Views","sum"),AddToCart=("AddToCart","sum"),Purchase=("Purchase","sum")
            ).reset_index()
            cat_funnel["View→Cart %"]     = (cat_funnel["AddToCart"]/cat_funnel["Views"]*100).round(1)
            cat_funnel["Cart→Purchase %"] = (cat_funnel["Purchase"]/cat_funnel["AddToCart"]*100).round(1)
            fig_cf = px.bar(cat_funnel,x="Category",y=["View→Cart %","Cart→Purchase %"],
                             barmode="group",title="Conversion Rates by Category",
                             template="plotly_dark",
                             color_discrete_map={"View→Cart %":"#00ff88","Cart→Purchase %":"#7c4dff"})
            fig_cf.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                  font_color="#e0e0e0",height=420)
            st.plotly_chart(fig_cf,use_container_width=True)

        drop_stages = ["Views→Cart","Cart→Checkout","Checkout→Purchase"]
        drop_values = [
            round((1-fdf["AddToCart"].sum()/fdf["Views"].sum())*100,1),
            round((1-fdf["Checkout"].sum()/fdf["AddToCart"].sum())*100,1),
            round((1-fdf["Purchase"].sum()/fdf["Checkout"].sum())*100,1),
        ]
        fig_drop = px.bar(x=drop_stages,y=drop_values,title="Drop-off Rate per Funnel Stage (%)",
                           template="plotly_dark",color=drop_values,color_continuous_scale="Reds",
                           text=[f"{v}%" for v in drop_values])
        fig_drop.update_traces(textposition="outside")
        fig_drop.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e0e0e0",height=350,showlegend=False)
        st.plotly_chart(fig_drop,use_container_width=True)

    with t2:
        ch_stats = completed.groupby("Channel").agg(
            Customers=("CustomerID","nunique"),Revenue=("Revenue","sum"),
            Orders=("OrderID","count"),AvgOrderValue=("Revenue","mean"),
        ).reset_index().sort_values("Revenue",ascending=False)
        ch_stats["Rev per Customer"] = (ch_stats["Revenue"]/ch_stats["Customers"]).round(2)

        col1,col2 = st.columns(2)
        with col1:
            fig_ch = px.bar(ch_stats,x="Channel",y="Revenue",color="AvgOrderValue",
                             color_continuous_scale="Greens",title="Revenue by Channel",
                             template="plotly_dark",text="Revenue")
            fig_ch.update_traces(texttemplate="$%{text:,.0f}",textposition="outside")
            fig_ch.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                  font_color="#e0e0e0",height=380,showlegend=False)
            st.plotly_chart(fig_ch,use_container_width=True)

        with col2:
            fig_ch2 = px.scatter(ch_stats,x="Customers",y="Rev per Customer",size="Orders",
                                  color="Channel",hover_name="Channel",
                                  title="Channel Efficiency (size=orders)",template="plotly_dark",
                                  color_discrete_sequence=px.colors.qualitative.Set2,size_max=50)
            fig_ch2.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e0e0e0",height=380)
            st.plotly_chart(fig_ch2,use_container_width=True)
        st.dataframe(ch_stats.style.background_gradient(subset=["Revenue","Rev per Customer"],cmap="Greens"),
                     use_container_width=True)

    with t3:
        order_counts = completed.groupby("CustomerID")["OrderID"].count().reset_index()
        order_counts.columns = ["CustomerID","OrderCount"]
        order_counts["Type"] = order_counts["OrderCount"].apply(lambda x:"Repeat 🔁" if x>1 else "New 🆕")

        col1,col2 = st.columns(2)
        with col1:
            type_sum = order_counts["Type"].value_counts().reset_index()
            type_sum.columns = ["Type","Count"]
            fig_type = px.pie(type_sum,names="Type",values="Count",title="New vs Repeat Customers",
                               template="plotly_dark",color_discrete_sequence=["#00ff88","#7c4dff"])
            fig_type.update_traces(textposition="inside",textinfo="percent+label")
            fig_type.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                    font_color="#e0e0e0",height=380)
            st.plotly_chart(fig_type,use_container_width=True)

        with col2:
            repeat_merged = completed.merge(order_counts[["CustomerID","Type"]],on="CustomerID",how="left")
            rev_type = repeat_merged.groupby("Type")["Revenue"].sum().reset_index()
            fig_rt = px.bar(rev_type,x="Type",y="Revenue",title="Revenue: New vs Repeat",
                             template="plotly_dark",color="Type",
                             color_discrete_sequence=["#7c4dff","#00ff88"])
            fig_rt.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                  font_color="#e0e0e0",height=380,showlegend=False)
            st.plotly_chart(fig_rt,use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: GEO ANALYTICS
# ─────────────────────────────────────────────
def show_geo(df):
    st.markdown('<p class="section-title">🗺️ Geo Revenue Intelligence</p>', unsafe_allow_html=True)
    fdf = apply_filters(df)
    completed = fdf[fdf["Status"]=="Completed"]

    col1,col2 = st.columns(2)
    with col1:
        reg_rev = completed.groupby("Region").agg(
            Revenue=("Revenue","sum"),Orders=("OrderID","count"),
            Customers=("CustomerID","nunique"),Profit=("Profit","sum"),
        ).reset_index()
        reg_rev["Margin %"] = (reg_rev["Profit"]/reg_rev["Revenue"]*100).round(1)
        fig = px.bar(reg_rev.sort_values("Revenue",ascending=False),
                      x="Region",y="Revenue",color="Margin %",
                      color_continuous_scale="Greens",title="Revenue by Region",
                      template="plotly_dark",text="Revenue")
        fig.update_traces(texttemplate="$%{text:,.0f}",textposition="outside")
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                           font_color="#e0e0e0",height=400,showlegend=False)
        st.plotly_chart(fig,use_container_width=True)

    with col2:
        fig2 = px.pie(reg_rev,names="Region",values="Revenue",
                       title="Revenue Share by Region",template="plotly_dark",
                       color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_traces(textposition="inside",textinfo="percent+label")
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#e0e0e0",height=400)
        st.plotly_chart(fig2,use_container_width=True)

    state_rev = completed.groupby(["Region","State"]).agg(
        Revenue=("Revenue","sum"),Orders=("OrderID","count"),Profit=("Profit","sum")
    ).reset_index()
    state_rev["Margin %"] = (state_rev["Profit"]/state_rev["Revenue"]*100).round(1)

    col3,col4 = st.columns(2)
    with col3:
        fig3 = px.bar(state_rev.sort_values("Revenue",ascending=False),
                       x="State",y="Revenue",color="Region",title="Revenue by State",
                       template="plotly_dark",color_discrete_sequence=px.colors.qualitative.Set2)
        fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#e0e0e0",height=420,xaxis_tickangle=-30)
        st.plotly_chart(fig3,use_container_width=True)

    with col4:
        fig4 = px.sunburst(state_rev,path=["Region","State"],values="Revenue",
                            color="Margin %",color_continuous_scale="RdYlGn",
                            title="Revenue Sunburst: Region → State",template="plotly_dark")
        fig4.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#e0e0e0",height=420)
        st.plotly_chart(fig4,use_container_width=True)

    col5,col6 = st.columns(2)
    with col5:
        dev_reg = completed.groupby(["Region","Device"])["Revenue"].sum().reset_index()
        fig5 = px.bar(dev_reg,x="Region",y="Revenue",color="Device",barmode="stack",
                       title="Revenue by Region & Device",template="plotly_dark",
                       color_discrete_sequence=["#00ff88","#7c4dff","#ff6d00"])
        fig5.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#e0e0e0",height=380)
        st.plotly_chart(fig5,use_container_width=True)

    with col6:
        ch_reg = completed.groupby(["Region","Channel"])["Revenue"].sum().reset_index()
        fig6 = px.bar(ch_reg,x="Region",y="Revenue",color="Channel",barmode="stack",
                       title="Revenue by Region & Channel",template="plotly_dark",
                       color_discrete_sequence=px.colors.qualitative.Set2)
        fig6.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#e0e0e0",height=380)
        st.plotly_chart(fig6,use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: DATA EXPLORER
# ─────────────────────────────────────────────
def show_explorer(df):
    st.markdown('<p class="section-title">📊 Data Explorer</p>', unsafe_allow_html=True)
    fdf = apply_filters(df)

    with st.expander("📋 Dataset Overview"):
        p1,p2,p3,p4 = st.columns(4)
        with p1: st.metric("Rows",    f"{len(fdf):,}")
        with p2: st.metric("Columns", f"{len(fdf.columns)}")
        with p3: st.metric("Missing", f"{fdf.isnull().sum().sum():,}")
        with p4: st.metric("Numeric", f"{fdf.select_dtypes(include=np.number).shape[1]}")
        st.dataframe(fdf.describe().round(2),use_container_width=True)

    st.markdown("**🎨 Custom Chart Builder**")
    num_cols = fdf.select_dtypes(include=np.number).columns.tolist()
    all_cols = fdf.columns.tolist()
    cat_cols = fdf.select_dtypes(include="object").columns.tolist()

    c1,c2,c3,c4 = st.columns(4)
    with c1: chart_t = st.selectbox("Chart",["Bar","Line","Scatter","Histogram","Box","Violin","Pie"])
    with c2: x_col   = st.selectbox("X Axis",all_cols)
    with c3: y_col   = st.selectbox("Y Axis",num_cols if num_cols else all_cols)
    with c4: clr_col = st.selectbox("Color By",["None"]+cat_cols)

    if st.button("🎨 Generate Chart",type="primary"):
        try:
            clr = clr_col if clr_col!="None" else None
            kws = dict(template="plotly_dark",color=clr,
                       color_discrete_sequence=px.colors.qualitative.Set2)
            if chart_t=="Bar":
                grp = fdf.groupby(x_col)[y_col].mean().reset_index()
                fig = px.bar(grp,x=x_col,y=y_col,**kws)
            elif chart_t=="Line":
                fig = px.line(fdf.sort_values(x_col),x=x_col,y=y_col,**kws)
            elif chart_t=="Scatter":
                fig = px.scatter(fdf,x=x_col,y=y_col,opacity=0.6,**kws)
            elif chart_t=="Histogram":
                fig = px.histogram(fdf,x=x_col,**kws)
            elif chart_t=="Box":
                fig = px.box(fdf,x=x_col,y=y_col,**kws)
            elif chart_t=="Violin":
                fig = px.violin(fdf,x=x_col,y=y_col,box=True,**kws)
            else:
                vc = fdf[x_col].value_counts().reset_index()
                vc.columns = [x_col,"Count"]
                fig = px.pie(vc,names=x_col,values="Count",**kws)
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                               font_color="#e0e0e0",height=450)
            st.plotly_chart(fig,use_container_width=True)
        except Exception as e:
            st.error(f"Chart error: {e}")

    st.markdown("**✏️ Editable Data Table**")
    edited = st.data_editor(fdf.head(500),num_rows="dynamic",use_container_width=True)
    st.download_button("⬇️ Export CSV",data=edited.to_csv(index=False),
                       file_name="cartiq_export.csv",mime="text/csv")


# ─────────────────────────────────────────────
# SMART INSIGHTS ENGINE
# ─────────────────────────────────────────────
def show_insights(df):
    st.markdown("---")
    st.markdown("### 🧠 Smart Business Insights")
    insights = []
    completed = df[df["Status"]=="Completed"]

    monthly = completed.groupby("Month")["Revenue"].sum()
    if len(monthly) >= 2:
        last,prev = monthly.iloc[-1], monthly.iloc[-2]
        growth = (last-prev)/prev*100
        if growth > 0:
            insights.append(f"📈 **Revenue Growing**: Last month **${last:,.0f}** — up **{growth:.1f}%** vs prior month.")
        else:
            insights.append(f"📉 **Revenue Declining**: Down **{abs(growth):.1f}%** to **${last:,.0f}**. Review marketing & product mix.")

    cat_rev = completed.groupby("Category")["Revenue"].sum()
    insights.append(f"🏆 **Top Category**: **{cat_rev.idxmax()}** leads at **${cat_rev.max():,.0f}**. Double down here.")

    margin = completed["Profit"].sum()/completed["Revenue"].sum()*100
    if margin < 35:
        insights.append(f"⚠️ **Margin Alert**: Profit margin **{margin:.1f}%** below 35% benchmark. Review cost & discounting.")
    else:
        insights.append(f"✅ **Healthy Margins**: Profit margin **{margin:.1f}%** exceeds the 35% e-commerce benchmark.")

    ret_rate = (df["Status"]=="Returned").mean()*100
    if ret_rate > 10:
        insights.append(f"🔄 **High Returns**: **{ret_rate:.1f}%** return rate. Investigate product descriptions & quality.")
    else:
        insights.append(f"✅ **Low Return Rate**: Only **{ret_rate:.1f}%** returns — customers are satisfied.")

    ch_rev = completed.groupby("Channel")["Revenue"].sum()
    insights.append(f"📣 **Best Channel**: **{ch_rev.idxmax()}** drives **${ch_rev.max():,.0f}**. Increase budget here.")

    avg_del = completed["DeliveryDays"].mean()
    insights.append(f"🚚 **Avg Delivery**: **{avg_del:.1f} days**. {'Consider faster shipping options.' if avg_del>7 else 'Delivery speed is competitive.'}")

    for ins in insights:
        st.markdown(f'<div class="insight-card">{ins}</div>',unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADER SECTION
# ─────────────────────────────────────────────
def show_data_loader():
    st.markdown("""
    <div class="hero-banner">
        <h1>🛒 CartIQ</h1>
        <p>E-Commerce Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📂 Load Your Dataset")
    lc1, lc2, lc3 = st.columns(3)

    with lc1:
        st.markdown("""
        <div style="background:#0d1117;border:1px solid #00ff8844;border-radius:12px;padding:1.2rem;text-align:center;">
            <div style="font-size:2rem;">📁</div>
            <p style="color:#00ff88;font-weight:700;margin:0.3rem 0;">Upload CSV</p>
            <p style="color:#888;font-size:0.8rem;">Upload your own e-commerce orders CSV</p>
        </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="csv_upload", label_visibility="collapsed")
        if uploaded:
            try:
                df = pd.read_csv(uploaded)
                df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")
                df["Month"]     = df["OrderDate"].dt.to_period("M").astype(str)
                df["Quarter"]   = df["OrderDate"].dt.to_period("Q").astype(str)
                df["DayOfWeek"] = df["OrderDate"].dt.day_name()
                st.session_state.ecom_df = df
                st.success(f"✅ Loaded **{len(df):,}** rows × **{len(df.columns)}** columns")
                st.rerun()
            except Exception as e:
                st.error(f"Upload error: {e}")

    with lc2:
        st.markdown("""
        <div style="background:#0d1117;border:1px solid #00ff8844;border-radius:12px;padding:1.2rem;text-align:center;">
            <div style="font-size:2rem;">📄</div>
            <p style="color:#00ff88;font-weight:700;margin:0.3rem 0;">Sample Dataset</p>
            <p style="color:#888;font-size:0.8rem;">Use the included ecommerce_dataset.csv (5,000 orders)</p>
        </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        import os
        sample_path = os.path.join(os.path.dirname(__file__), "ecommerce_dataset.csv")
        if st.button("📄 Load Sample CSV", use_container_width=True, key="load_sample"):
            try:
                df = pd.read_csv(sample_path)
                df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")
                df["Month"]     = df["OrderDate"].dt.to_period("M").astype(str)
                df["Quarter"]   = df["OrderDate"].dt.to_period("Q").astype(str)
                df["DayOfWeek"] = df["OrderDate"].dt.day_name()
                st.session_state.ecom_df = df
                st.success(f"✅ Loaded sample dataset — {len(df):,} orders ready!")
                st.rerun()
            except Exception as e:
                st.error(f"Could not load sample file: {e}")

    with lc3:
        st.markdown("""
        <div style="background:#0d1117;border:1px solid #00ff8844;border-radius:12px;padding:1.2rem;text-align:center;">
            <div style="font-size:2rem;">⚡</div>
            <p style="color:#00ff88;font-weight:700;margin:0.3rem 0;">Auto-Generate</p>
            <p style="color:#888;font-size:0.8rem;">Instantly generate a fresh 5,000-order synthetic dataset</p>
        </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("⚡ Generate Dataset", type="primary", use_container_width=True, key="gen_data"):
            with st.spinner("Generating dataset..."):
                st.session_state.ecom_df = generate_ecom_data()
            st.success("✅ 5,000 synthetic orders generated!")
            st.rerun()

    # Show CSV preview & download
    st.markdown("---")
    st.markdown("### 📥 Download Sample Dataset")
    st.caption("Use this CSV to test the dashboard — upload it via the Upload CSV option above.")
    import os
    sample_path = os.path.join(os.path.dirname(__file__), "ecommerce_dataset.csv")
    if os.path.exists(sample_path):
        with open(sample_path, "rb") as f:
            st.download_button(
                "⬇️ Download ecommerce_dataset.csv",
                data=f,
                file_name="ecommerce_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        # Preview
        preview = pd.read_csv(sample_path)
        st.markdown(f"**Preview** — {len(preview):,} rows × {len(preview.columns)} columns")
        st.dataframe(preview.head(10), use_container_width=True)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    page = st.session_state.page

    # Show loader if no data yet
    if st.session_state.ecom_df is None:
        render_sidebar(None)
        show_data_loader()
        return

    df = st.session_state.ecom_df

    render_sidebar(df)

    page = st.session_state.page

    if page == "home":
        show_home(df)
    elif page == "revenue":
        show_revenue(df)
    elif page == "customers":
        show_customers(df)
    elif page == "products":
        show_products(df)
    elif page == "funnel":
        show_funnel(df)
    elif page == "geo":
        show_geo(df)
    elif page == "explorer":
        show_explorer(df)
    else:
        st.session_state.page = "home"
        show_home(df)


if __name__ == "__main__":
    main()
