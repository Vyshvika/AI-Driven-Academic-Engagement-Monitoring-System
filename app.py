import streamlit as st
import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------- Login Credentials ----------------
users = {
    "admin": "admin123",
    "teacher": "teacher123"
}

# ---------------- Login Function ----------------
def login():

    st.title("Academic Engagement Monitoring System")
    st.subheader("Login Page")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):

        if username in users and users[username] == password:

            st.session_state["logged_in"] = True
            st.session_state["username"] = username

        else:
            st.error("Invalid username or password")


# ---------------- Dashboard ----------------
def dashboard():

    st.sidebar.success(f"Welcome {st.session_state['username'].capitalize()}")

    st.title("Academic Engagement Monitoring Dashboard")

    # Load trained model
    model = joblib.load("xgboost_learning_model.pkl")

    uploaded_file = st.file_uploader("Upload Dataset", type=["csv"])

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        # ---------------- Feature Engineering ----------------

        df["time_spent_sec"] = df["elapsed_time"] / 1000
        df["avg_time_session"] = df.groupby("solving_id")["time_spent_sec"].transform("mean")
        df["attempt_order"] = df.groupby("solving_id").cumcount() + 1

        features = [
            "time_spent_sec",
            "avg_time_session"
        ]

        X = df[features]

        # ---------------- Model Prediction ----------------

        df["predicted_cluster"] = model.predict(X)

        # ---------------- Analytics Metrics ----------------

        avg_time = round(df["time_spent_sec"].mean(), 2)
        active_students = df["solving_id"].nunique()
        fatigue_students = len(df[df["predicted_cluster"] == 2])
        avg_session_time = round(df["avg_time_session"].mean(), 2)

        st.subheader("Engagement Analytics Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Avg Response Time (sec)", avg_time)
        col2.metric("Active Students", active_students)
        col3.metric("Fatigue Detected", fatigue_students)
        col4.metric("Avg Session Time", avg_session_time)

        st.divider()

        # ---------------- Dataset Preview ----------------

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        # ---------------- Engagement Distribution ----------------

        st.subheader("Engagement Distribution")

        fig, ax = plt.subplots()
        sns.countplot(x="predicted_cluster", data=df, ax=ax)

        ax.set_xlabel("Engagement Cluster")
        ax.set_ylabel("Students")

        st.pyplot(fig)

        # ---------------- Response Time Trend ----------------

        st.subheader("Learning Response Time Trend")

        trend_data = df.groupby("attempt_order")["time_spent_sec"].mean()

        fig2, ax2 = plt.subplots()

        ax2.plot(trend_data.index, trend_data.values)

        ax2.set_xlabel("Attempt Order")
        ax2.set_ylabel("Average Time Spent")

        st.pyplot(fig2)

        # ---------------- Recommendation Logic ----------------

        def recommend(cluster):

            if cluster == 0:
                return "Provide harder question"

            elif cluster == 1:
                return "Provide easier question"

            elif cluster == 2:
                return "Student fatigue detected - suggest break"

            else:
                return "Maintain current difficulty"

        df["recommendation"] = df["predicted_cluster"].apply(recommend)

        st.subheader("Adaptive Learning Recommendations")

        st.dataframe(df[["solving_id","predicted_cluster","recommendation"]].head())

        # ---------------- Engagement Alerts ----------------

        st.subheader("Low Engagement Alerts")

        low_engagement = df[df["predicted_cluster"] == 2]

        if len(low_engagement) > 0:

            st.warning(f"{len(low_engagement)} students showing fatigue or low engagement")

            st.dataframe(low_engagement[["solving_id","time_spent_sec"]].head())

        else:

            st.success("All students are actively engaged")


# ---------------- App Controller ----------------

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if st.session_state["logged_in"]:
    dashboard()
else:
    login()