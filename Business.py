# ultimate_executive_dashboard_robust.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
from prophet import Prophet
import seaborn as sns
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import pdfkit
import io

# --- Page Config & Dark Theme ---
st.set_page_config(page_title="Executive Robust BI Dashboard", layout="wide")
st.markdown("""
<style>
body {background-color: #1e1e1e; color: #ffffff;}
.stButton>button {background-color: #FFD700; color: #000000; border-radius:8px;}
.kpi-card {background-color:#333333; padding:20px; border-radius:15px; box-shadow:2px 2px 10px #000000; text-align:center; margin-bottom:10px;}
h1,h2,h3,h4,h5,h6 {color: #FFD700;}
</style>
""", unsafe_allow_html=True)
st.title("🚀 Executive Robust Business Dashboard")

# --- Sidebar Navigation ---
menu = ["🏠 Overview","📊 Visualizations","🤖 Predictive Modeling","⏱ Forecasting","💡 Insights","🔮 Simulation","📄 Report"]
choice = st.sidebar.radio("Navigation", menu)

# --- File Upload ---
uploaded_file = st.sidebar.file_uploader("Upload CSV/Excel file", type=["csv","xlsx"])
if uploaded_file:
    df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    date_cols = df.select_dtypes(include=['datetime','object']).columns.tolist()
    
    # --- Sidebar Filters ---
    st.sidebar.header("Filters")
    filter_cols = st.sidebar.multiselect("Filter Columns", df.columns.tolist())
    filtered_df = df.copy()
    for col in filter_cols:
        selected = st.sidebar.multiselect(f"{col} Filter", df[col].unique(), default=df[col].unique())
        filtered_df = filtered_df[filtered_df[col].isin(selected)]

    # --- Safe Date Handling ---
    if date_cols:
        date_col = st.selectbox("Select Date Column (for forecasting & growth)", date_cols)
        filtered_df[date_col] = pd.to_datetime(filtered_df[date_col], errors='coerce')
        filtered_df = filtered_df.dropna(subset=[date_col])

    # --- KPI Cards ---
    st.subheader("📊 Key Metrics with Icons")
    kpis = [
        {"name": f"Total {numeric_cols[0]}", "value": filtered_df[numeric_cols[0]].sum(), "icon":"💰"},
        {"name": f"Average {numeric_cols[0]}", "value": filtered_df[numeric_cols[0]].mean(), "icon":"📊"},
        {"name": f"Growth {numeric_cols[1]}" if len(numeric_cols)>1 else "N/A", 
         "value": ((filtered_df[numeric_cols[1]].sum() - filtered_df[numeric_cols[1]].min())/max(filtered_df[numeric_cols[1]].min(),1))*100 if len(numeric_cols)>1 else 0, 
         "icon":"📈"},
        {"name": "Total Rows", "value": filtered_df.shape[0], "icon":"📋"}
    ]
    cols = st.columns(len(kpis))
    for idx, kpi in enumerate(kpis):
        with cols[idx]:
            st.markdown(f"""
            <div class='kpi-card'>
                <h2>{kpi["icon"]}</h2>
                <h3>{kpi["name"]}</h3>
                <h2>{kpi["value"]:.2f}</h2>
            </div>
            """, unsafe_allow_html=True)
            with st.expander(f"Show details for {kpi['name']}"):
                if kpi['name'] != "Total Rows":
                    col_name = kpi['name'].split()[-1]
                    st.write(f"Minimum: {filtered_df[col_name].min():.2f}")
                    st.write(f"Maximum: {filtered_df[col_name].max():.2f}")
                    st.write(f"Std Dev: {filtered_df[col_name].std():.2f}")
                    if date_cols:
                        last_period = filtered_df[filtered_df[date_col] < filtered_df[date_col].max()]
                        if not last_period.empty:
                            prev_value = last_period[col_name].sum()
                            growth = ((kpi['value']-prev_value)/prev_value)*100 if prev_value!=0 else 0
                            st.write(f"Growth from previous period: {growth:.2f}%")

    # --- Navigation ---
    if choice == "🏠 Overview":
        st.subheader("Filtered Data Preview")
        st.dataframe(filtered_df.head())

    elif choice == "📊 Visualizations":
        st.subheader("📈 Interactive Visualizations")
        if numeric_cols:
            x_col = st.selectbox("X-axis", numeric_cols, index=0)
            y_col = st.selectbox("Y-axis", numeric_cols, index=1)
            color_col = st.selectbox("Color By (Optional)", [None]+filtered_df.columns.tolist())
            st.plotly_chart(px.bar(filtered_df, x=x_col, y=y_col, color=color_col, template='plotly_dark', title=f"{y_col} by {x_col}"), use_container_width=True)
            st.plotly_chart(px.line(filtered_df, x=x_col, y=y_col, color=color_col, template='plotly_dark', title=f"{y_col} Trend by {x_col}"), use_container_width=True)
            
            st.subheader("Top/Bottom 5")
            st.write("Top 5:", filtered_df.nlargest(5, y_col)[[x_col, y_col]])
            st.write("Bottom 5:", filtered_df.nsmallest(5, y_col)[[x_col, y_col]])

        st.subheader("Correlation Heatmap")
        plt.figure(figsize=(10,6))
        sns.heatmap(filtered_df.corr(), annot=True, cmap="coolwarm")
        st.pyplot(plt)

    elif choice == "🤖 Predictive Modeling":
        st.subheader("Predictive Modeling")
        target = st.selectbox("Select Target Column", filtered_df.columns)
        features = st.multiselect("Select Feature Columns", filtered_df.columns.drop(target))
        if st.button("Train Model"):
            X, y = filtered_df[features], filtered_df[target]
            if X.shape[0] < 2:
                st.warning("Not enough data to train the model. Please adjust filters or choose different features.")
            else:
                task_type = "Regression" if np.issubdtype(y.dtype, np.number) else "Classification"
                model = RandomForestRegressor() if task_type=="Regression" else RandomForestClassifier()
                test_size = 0.2 if X.shape[0] > 1 else 0.0
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                metric = mean_squared_error(y_test, y_pred) if task_type=="Regression" else accuracy_score(y_test, y_pred)
                st.metric(f"{task_type} Metric", f"{metric:.2f}" if task_type=="Regression" else f"{metric*100:.2f}%")
                importance = pd.DataFrame({"Feature": features, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False)
                st.subheader("Feature Importance"); st.bar_chart(importance.set_index("Feature"))
                pred_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
                st.dataframe(pred_df)
                st.download_button("Download Predictions", pred_df.to_csv(index=False), "predictions.csv", "text/csv")

    elif choice == "⏱ Forecasting":
        st.subheader("Time-Series Forecasting")
        if date_cols and numeric_cols:
            value_col = st.selectbox("Value Column", numeric_cols)
            ts_df = filtered_df[[date_col, value_col]].copy()
            ts_df[date_col] = pd.to_datetime(ts_df[date_col], errors='coerce')
            ts_df = ts_df.dropna(subset=[date_col])
            ts_df = ts_df.rename(columns={date_col:'ds', value_col:'y'})
            if ts_df.shape[0] < 2:
                st.warning("Not enough valid dates for forecasting.")
            else:
                model = Prophet(); model.fit(ts_df)
                future = model.make_future_dataframe(periods=30)
                forecast = model.predict(future)
                st.plotly_chart(px.line(forecast, x='ds', y='yhat', template='plotly_dark', title="Forecast"), use_container_width=True)
                st.dataframe(forecast[['ds','yhat','yhat_lower','yhat_upper']])
                st.download_button("Download Forecast", forecast[['ds','yhat','yhat_lower','yhat_upper']].to_csv(index=False), "forecast.csv", "text/csv")

    elif choice == "💡 Insights":
        st.subheader("Automatic Insights")
        if numeric_cols:
            top_cols = filtered_df[numeric_cols].sum().sort_values(ascending=False).head(3).index.tolist()
            st.write(f"Top 3 Columns by Total Value: {', '.join(top_cols)}")
            for col in top_cols:
                st.write(f"Highest {col}: {filtered_df[col].max()}")
                st.write(f"Lowest {col}: {filtered_df[col].min()}")

    elif choice == "🔮 Simulation":
        st.subheader("Multi-Feature What-If Simulation")
        sim_target = st.selectbox("Target Column", filtered_df.columns)
        sim_features = st.multiselect("Adjustable Features (2 for 3D)", filtered_df.columns.drop(sim_target))
        if sim_target and len(sim_features)==2:
            if filtered_df.shape[0] < 2:
                st.warning("Not enough data to run simulation.")
            else:
                X = filtered_df[sim_features]; y = filtered_df[sim_target]
                task_type = "Regression" if np.issubdtype(y.dtype, np.number) else "Classification"
                sim_model = RandomForestRegressor() if task_type=="Regression" else RandomForestClassifier()
                sim_model.fit(X, y)
                sim_input = {}
                for feat in sim_features:
                    min_val, max_val = float(filtered_df[feat].min()), float(filtered_df[feat].max())
                    mean_val = float(filtered_df[feat].mean())
                    step = (max_val-min_val)/50 if max_val!=min_val else 1
                    sim_input[feat] = st.slider(feat, min_val, max_val, mean_val, step=step)
                sim_df = pd.DataFrame([sim_input])
                sim_pred = sim_model.predict(sim_df)[0]
                st.metric(f"Predicted {sim_target}", f"{sim_pred:.2f}" if task_type=="Regression" else sim_pred)
                # 3D surface
                f1_vals = np.linspace(filtered_df[sim_features[0]].min(), filtered_df[sim_features[0]].max(), 30)
                f2_vals = np.linspace(filtered_df[sim_features[1]].min(), filtered_df[sim_features[1]].max(), 30)
                F1, F2 = np.meshgrid(f1_vals, f2_vals); Z = np.zeros_like(F1)
                for i in range(F1.shape[0]):
                    for j in range(F1.shape[1]):
                        inp = sim_input.copy(); inp[sim_features[0]] = F1[i,j]; inp[sim_features[1]] = F2[i,j]
                        Z[i,j] = sim_model.predict(pd.DataFrame([inp]))[0]
                fig3d = go.Figure(data=[go.Surface(z=Z, x=F1, y=F2)])
                fig3d.update_layout(title=f"{sim_target} Surface", scene=dict(xaxis_title=sim_features[0], yaxis_title=sim_features[1], zaxis_title=sim_target))
                st.plotly_chart(fig3d, use_container_width=True)

    elif choice == "📄 Report":
        st.subheader("Generate Full Executive PDF Report")
        report_name = st.text_input("Enter Report Name", "Ultimate_BI_Report")
        if st.button("Generate PDF Report"):
            kpi_html = "<h2>KPIs</h2><ul>"
            for col in numeric_cols[:4]: kpi_html += f"<li>{col}: {filtered_df[col].sum():,.2f}</li>"
            kpi_html += "</ul>"
            fig_bar = px.bar(filtered_df, x=numeric_cols[0], y=numeric_cols[1], template='plotly_dark')
            fig_line = px.line(filtered_df, x=numeric_cols[0], y=numeric_cols[1], template='plotly_dark')
            bar_img = io.BytesIO(); fig_bar.write_image(bar_img, format="png", width=800, height=400); bar_img.seek(0)
            line_img = io.BytesIO(); fig_line.write_image(line_img, format="png", width=800, height=400); line_img.seek(0)
            plt.figure(figsize=(8,5)); sns.heatmap(filtered_df.corr(), annot=True, cmap="coolwarm"); heatmap_buf = io.BytesIO(); plt.savefig(heatmap_buf, format='png', bbox_inches='tight'); heatmap_buf.seek(0); plt.close()
            def img_to_base64(img_buf): return base64.b64encode(img_buf.getvalue()).decode()
            bar_b64, line_b64, heatmap_b64 = img_to_base64(bar_img), img_to_base64(line_img), img_to_base64(heatmap_buf)
            html_content = f"""
            <html><head><title>{report_name}</title></head><body style='background-color:#1e1e1e;color:white'>
            <h1 style='text-align:center;color:#FFD700'>{report_name}</h1>
            {kpi_html}
            <h2>Visualizations</h2>
            <h3>Bar Chart</h3><img src="data:image/png;base64,{bar_b64}" width="800"/>
            <h3>Line Chart</h3><img src="data:image/png;base64,{line_b64}" width="800"/>
            <h3>Correlation Heatmap</h3><img src="data:image/png;base64,{heatmap_b64}" width="800"/>
            </body></html>"""
            pdf_file = BytesIO(); pdfkit.from_string(html_content, pdf_file); pdf_file.seek(0)
            b64_pdf = base64.b64encode(pdf_file.read()).decode()
            href = f'<a href="data:application/octet-stream;base64,{b64_pdf}" download="{report_name}.pdf">Download Full Executive PDF Report</a>'
            st.markdown(href, unsafe_allow_html=True)
