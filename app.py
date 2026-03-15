import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import re

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from PyPDF2 import PdfReader


# ---------------------------------
# PAGE CONFIG
# ---------------------------------

st.set_page_config(
    page_title="HireSight AI",
    layout="wide"
)

# ---------------------------------
# CUSTOM UI STYLE
# ---------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F4F6F9;
}

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5E7EB;
}

.stTextInput>div>div>input {
    border-radius: 8px;
    border: 1px solid #D1D5DB;
}

.stButton>button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    height: 42px;
    font-size: 16px;
    border: none;
}

.stButton>button:hover {
    background-color: #1D4ED8;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# LOGIN SESSION STATE
# ---------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


# ---------------------------------
# SIDEBAR LOGIN
# ---------------------------------

st.sidebar.title("HireSight AI")
st.sidebar.caption("Recruiter Control Panel")

if not st.session_state.logged_in:

    st.sidebar.subheader("🔐 Recruiter Login")

    username = st.sidebar.text_input("Username")
    password = st.sidebar.text_input("Password", type="password")

    login_button = st.sidebar.button("Login")

    if login_button:

        if username == "admin" and password == "1234":

            st.session_state.logged_in = True
            st.rerun()

        else:
            st.sidebar.error("Invalid credentials")

# ---------------------------------
# LOAD DATASET
# ---------------------------------

data = pd.read_csv("ai_hiring_audit_dataset.csv")

# ---------------------------------
# ENCODE DATA
# ---------------------------------

le_job = LabelEncoder()
le_edu = LabelEncoder()

data["Job_Category"] = le_job.fit_transform(data["Job_Category"])
data["Education_Level"] = le_edu.fit_transform(data["Education_Level"])

# ---------------------------------
# TRAIN ML MODEL
# ---------------------------------

X = data[[
"Job_Category",
"Years_Experience",
"Education_Level",
"Skill_Fit_Score",
"AI_Score"
]]

y = data["Final_Decision"]

X_train,X_test,y_train,y_test = train_test_split(
X,y,test_size=0.2,random_state=42
)

model = RandomForestClassifier(
n_estimators=100,
random_state=42
)

model.fit(X_train,y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test,pred)

# ---------------------------------
# DEEP LEARNING MODEL
# ---------------------------------

dl_model = Sequential()

dl_model.add(Dense(32,activation="relu",input_shape=(5,)))
dl_model.add(Dense(16,activation="relu"))
dl_model.add(Dense(1,activation="sigmoid"))

dl_model.compile(
optimizer="adam",
loss="binary_crossentropy",
metrics=["accuracy"]
)

dl_model.fit(
X_train,
y_train,
epochs=20,
batch_size=16,
verbose=0
)

loss,dl_accuracy = dl_model.evaluate(X_test,y_test,verbose=0)

# ---------------------------------
# SAVE CANDIDATE
# ---------------------------------

def save_candidate(data):

    df = pd.DataFrame([data])

    try:
        existing = pd.read_csv("candidate_database.csv")
        df = pd.concat([existing,df],ignore_index=True)
    except:
        pass

    df.to_csv("candidate_database.csv",index=False)


# ---------------------------------
# AFTER LOGIN SHOW APP
# ---------------------------------

if st.session_state.logged_in:

    st.title("🤖 HireSight AI")
    st.subheader("Intelligent Hiring Audit Platform")

    menu = st.sidebar.selectbox(
    "Navigation",
    [
    "Dashboard",
    "Candidate Prediction",
    "Bias Detection",
    "Resume Ranking",
    "Explainable AI",
    "Resume Analyzer",
    "Hiring Assistant",
    "Candidate Database"
    ]
    )

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

# ---------------------------------
# DASHBOARD
# ---------------------------------

    if menu == "Dashboard":

        st.header("📊 Hiring Analytics Dashboard")

        col1,col2,col3 = st.columns(3)

        col1.metric("Total Candidates",len(data))
        col2.metric("ML Model Accuracy",f"{round(accuracy*100,2)}%")
        col3.metric("DL Model Accuracy",f"{round(dl_accuracy*100,2)}%")

        st.subheader("Dataset Sample")
        st.dataframe(data.head())

        fig = px.scatter(
        data,
        x="AI_Score",
        y="Human_Score",
        color="Final_Decision"
        )

        st.plotly_chart(fig,use_container_width=True)

        fig2 = px.histogram(
        data,
        x="Score_Divergence",
        nbins=40
        )

        st.plotly_chart(fig2,use_container_width=True)

# ---------------------------------
# PREDICTION
# ---------------------------------

    elif menu == "Candidate Prediction":

        st.header("👤 Candidate Hiring Prediction")

        job = st.selectbox("Job Category",le_job.classes_)
        experience = st.slider("Years Experience",0,20)
        education = st.selectbox("Education Level",le_edu.classes_)
        skill = st.slider("Skill Fit Score",0,100)
        ai_score = st.slider("AI Score",0,100)

        job_enc = le_job.transform([job])[0]
        edu_enc = le_edu.transform([education])[0]

        if st.button("Predict Hiring Decision"):

            input_data = np.array([[
            job_enc,
            experience,
            edu_enc,
            skill,
            ai_score
            ]])

            prediction = model.predict(input_data)

            if prediction[0]==1:
                st.success("Candidate Likely to be HIRED")
            else:
                st.error("Candidate Likely to be REJECTED")

            candidate_record = {
            "Job":job,
            "Experience":experience,
            "Education":education,
            "Skill":skill,
            "AI_Score":ai_score,
            "Prediction":int(prediction[0])
            }

            save_candidate(candidate_record)

# ---------------------------------
# BIAS DETECTION
# ---------------------------------

    elif menu == "Bias Detection":

        st.header("⚖️ AI Bias Detection")

        agreement_counts = data["Decision_Agreement"].value_counts()

        fig = px.pie(
        values=agreement_counts,
        names=["Agree","Disagree"]
        )

        st.plotly_chart(fig)

        bias_cases = data[
        abs(data["Score_Divergence"])>20
        ]

        if len(bias_cases)>0:

            st.warning(
            f"{len(bias_cases)} potential biased decisions detected"
            )

            st.dataframe(bias_cases.head())

        else:
            st.success("No strong bias detected")

# ---------------------------------
# RESUME RANKING
# ---------------------------------

    elif menu == "Resume Ranking":

        st.header("🏆 AI Resume Ranking")

        ranking = data.copy()

        ranking["Ranking_Score"]=(
        ranking["Years_Experience"]*2 +
        ranking["Skill_Fit_Score"] +
        ranking["AI_Score"]
        )

        top = ranking.sort_values(
        "Ranking_Score",
        ascending=False
        ).head(10)

        st.dataframe(top)

# ---------------------------------
# EXPLAINABLE AI
# ---------------------------------

    elif menu == "Explainable AI":

        st.header("🔍 Feature Importance")

        importance = pd.DataFrame({
        "Feature":X.columns,
        "Importance":model.feature_importances_
        }).sort_values("Importance",ascending=False)

        fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h"
        )

        st.plotly_chart(fig)

# ---------------------------------
# RESUME ANALYZER
# ---------------------------------

    elif menu == "Resume Analyzer":

        st.header("📄 Resume Upload")

        uploaded_file = st.file_uploader(
        "Upload Resume PDF",
        type=["pdf"]
        )

        if uploaded_file:

            reader = PdfReader(uploaded_file)

            text=""

            for page in reader.pages:
                text+=page.extract_text()

            st.write(text[:1000])

            exp=len(re.findall(r"\d+ years",text.lower()))

            skills=[
            "python","machine learning","sql",
            "data analysis","java","cloud"
            ]

            skill_score=sum(
            skill in text.lower() for skill in skills
            )*15

            ai_score=exp*5+skill_score

            st.write("Estimated Experience:",exp)
            st.write("Skill Score:",skill_score)
            st.write("AI Score:",ai_score)

# ---------------------------------
# HIRING ASSISTANT
# ---------------------------------

    elif menu == "Hiring Assistant":

        st.header("💬 AI Hiring Assistant")

        q = st.text_input("Ask question")

        if q:

            q=q.lower()

            if "accuracy" in q:
                st.write(f"Model accuracy is {round(accuracy*100,2)}%")

            elif "bias" in q:
                st.write("Bias is detected using score divergence.")

            else:
                st.write("Ask about accuracy or bias.")

# ---------------------------------
# DATABASE
# ---------------------------------

    elif menu == "Candidate Database":

        st.header("📂 Candidate Database")

        try:
            db=pd.read_csv("candidate_database.csv")
            st.dataframe(db)

        except:
            st.write("No candidates saved yet.")
