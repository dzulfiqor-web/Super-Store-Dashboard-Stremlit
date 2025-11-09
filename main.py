
# Superstore Interactive Dashboard


import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# PAGE CONFIG 
st.set_page_config(
    page_title="Superstore Interactive Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# LOAD DATA 
@st.cache_data
def load_data():
    df = pd.read_csv("Data/Sample - Superstore.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    return df

df = load_data()

# SIDEBAR 
st.sidebar.title("🧭 Navigasi")
menu = st.sidebar.radio("Pilih Halaman:", ["Dashboard", "Data", "Model"])

# Sidebar Filters
st.sidebar.markdown("---")
st.sidebar.header("🔎 Filter Data")

region_filter = st.sidebar.multiselect(
    "Pilih Region:",
    options=df["Region"].unique(),
    default=list(df["Region"].unique())
)

category_filter = st.sidebar.multiselect(
    "Pilih Category:",
    options=df["Category"].unique(),
    default=list(df["Category"].unique())
)

min_sales, max_sales = st.sidebar.slider(
    "Filter Berdasarkan Nilai Penjualan:",
    float(df["Sales"].min()), float(df["Sales"].max()),
    (float(df["Sales"].min()), float(df["Sales"].max()))
)

filtered_df = df[
    (df["Region"].isin(region_filter)) &
    (df["Category"].isin(category_filter)) &
    (df["Sales"].between(min_sales, max_sales))
]


# DASHBOARD

if menu == "Dashboard":
    st.title("📊 Superstore Interactive Dashboard")

    total_sales = filtered_df["Sales"].sum()
    total_profit = filtered_df["Profit"].sum()
    total_orders = len(filtered_df)
    avg_discount = filtered_df["Discount"].mean() * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sales", f"${total_sales:,.0f}")
    col2.metric("Total Profit", f"${total_profit:,.0f}")
    col3.metric("Total Orders", f"{total_orders:,}")
    col4.metric("Avg Discount", f"{avg_discount:.1f}%")

    st.markdown("---")

    #VISUALISASI
    tab1, tab2, tab3 = st.tabs(["Kategori", "Wilayah", "Tren Waktu"])

    with tab1:
        st.subheader("Penjualan per Kategori")
        fig, ax = plt.subplots()
        sns.barplot(x="Category", y="Sales", data=filtered_df, palette="Blues_r", ax=ax)
        st.pyplot(fig)

    with tab2:
        st.subheader("Profit per Region")
        fig, ax = plt.subplots()
        sns.barplot(x="Region", y="Profit", data=filtered_df, palette="Greens", ax=ax)
        st.pyplot(fig)

    with tab3:
        st.subheader("Tren Penjualan Harian")
        daily_sales = filtered_df.groupby("Order Date")["Sales"].sum().reset_index()
        st.line_chart(daily_sales, x="Order Date", y="Sales")

    st.markdown("---")
    st.caption("Gunakan filter di sidebar untuk menyesuaikan tampilan dashboard.")


# DATA PREVIEW

elif menu == "Data":
    st.title("📄 DATASET")

    st.write("Gunakan filter di sidebar secara interaktif.")
    st.dataframe(filtered_df.head(20))

    st.markdown("#### Statistik Ringkas")
    st.dataframe(filtered_df.describe().T)

    st.markdown("#### Informasi Kolom")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"Jumlah Baris: {filtered_df.shape[0]}")
    with col2:
        st.write(f"Jumlah Kolom: {filtered_df.shape[1]}")


# MACHINE LEARNING

elif menu == "Model":
    st.title("📠 Prediksi Profit Order")

    st.write("Model untuk memprediksi apakah order akan menghasilkan profit (1) atau rugi (0).")

    df_model = filtered_df.copy()
    df_model["Target"] = (df_model["Profit"] > 0).astype(int)
    X = df_model[["Sales", "Quantity", "Discount"]]
    y = df_model["Target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.metric("Akurasi Model", f"{acc:.2%}")

    st.subheader("Feature Importance")
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
    fig, ax = plt.subplots()
    importances.plot(kind="barh", color="#4b9cd3", ax=ax)
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Uji Prediksi Manual")

    with st.form("predict_form"):
        sales_input = st.number_input("Sales", min_value=0.0, value=500.0)
        qty_input = st.number_input("Quantity", min_value=1, value=2)
        discount_input = st.slider("Discount", 0.0, 1.0, 0.1)
        submitted = st.form_submit_button("Prediksi")

        if submitted:
            pred_df = pd.DataFrame([[sales_input, qty_input, discount_input]], columns=X.columns)
            result = model.predict(pred_df)[0]
            if result == 1:
                st.success("💲 Order ini kemungkinan menghasilkan **Profit**.")
            else:
                st.error("📉 Order ini kemungkinan mengalami **Kerugian**.")
