import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import plotly.express as px

st.set_page_config(page_title="Soccer Half Goals Analyzer", layout="wide")

st.title("⚽ Soccer — Half Goals Analyzer & Predictor")
st.write("Upload a CSV of matches (or use the sample) with columns: Date, League, HomeTeam, AwayTeam, HTHG, HTAG, FTHG, FTAG.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
use_sample = st.checkbox("Use sample multi-league data", value=True)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error("Couldn't read CSV: " + str(e))
        st.stop()
elif use_sample:
    df = pd.read_csv("matches_sample_multileague.csv")
else:
    st.info("Upload a CSV or check 'Use sample' to load demo data.")
    st.stop()

# Basic cleaning & feature creation
required = ["HTHG","HTAG","FTHG","FTAG","HomeTeam","AwayTeam","League"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"Missing required columns: {missing}. Please upload a CSV with these columns.")
    st.stop()

df["First_Half_Goals"] = df["HTHG"] + df["HTAG"]
df["Full_Time_Goals"] = df["FTHG"] + df["FTAG"]
df["Second_Half_Goals"] = df["Full_Time_Goals"] - df["First_Half_Goals"]

def which_half(r):
    if r["First_Half_Goals"] > r["Second_Half_Goals"]:
        return "1H"
    elif r["Second_Half_Goals"] > r["First_Half_Goals"]:
        return "2H"
    else:
        return "Equal"

df["Higher_Scoring_Half"] = df.apply(which_half, axis=1)

# Summary stats
st.header("Summary")
col1, col2, col3 = st.columns(3)
tot = len(df)
counts = df["Higher_Scoring_Half"].value_counts().to_dict()
col1.metric("Total matches", tot)
col2.metric("Matches with 1H more goals", counts.get("1H",0))
col3.metric("Matches with 2H more goals", counts.get("2H",0))
st.write("Percentages:")
pct = {k: f'{v/tot:.1%}' for k,v in counts.items()}
st.write(pct)

# Charts
st.subheader("Distribution of Higher-Scoring Half")
fig = px.pie(names=list(counts.keys()), values=list(counts.values()), title="Higher-Scoring Half")
st.plotly_chart(fig, use_container_width=True)

# League breakdown
st.subheader("By League")
league_tab = df.groupby(["League","Higher_Scoring_Half"]).size().reset_index(name="count")
league_pivot = league_tab.pivot(index="League", columns="Higher_Scoring_Half", values="count").fillna(0)
st.dataframe(league_pivot.astype(int))

# Top teams comparison
st.subheader("Top teams — average goals per half (by team)")
teams = pd.concat([df[["HomeTeam","HTHG","FTHG"]].rename(columns={"HomeTeam":"Team","HTHG":"HTHG_h","FTHG":"FTHG_h"}),
                   df[["AwayTeam","HTAG","FTAG"]].rename(columns={"AwayTeam":"Team","HTAG":"HTHG_h","FTAG":"FTHG_h"})])
teams["First_Half"] = teams["HTHG_h"]
teams["Second_Half"] = teams["FTHG_h"] - teams["HTHG_h"]
team_stats = teams.groupby("Team")[["First_Half","Second_Half"]].mean().reset_index().sort_values("First_Half", ascending=False)
st.dataframe(team_stats.head(10).round(2))

# MODEL: basic prediction
st.header("Prediction — Train a simple model on this dataset")
st.write("We'll train a Random Forest model using team average 1H/2H goals as features. This is a basic example.")

# Compute team averages across dataset
team_first = pd.concat([df[["HomeTeam","HTHG"]].rename(columns={"HomeTeam":"Team","HTHG":"First_Half"}),
                        df[["AwayTeam","HTAG"]].rename(columns={"AwayTeam":"Team","HTAG":"First_Half"})]).groupby("Team").mean()["First_Half"]
team_second = pd.concat([(df[["HomeTeam","FTHG","HTHG"]].assign(Second_Half=lambda x: x["FTHG"]-x["HTHG"])[["HomeTeam","Second_Half"]].rename(columns={"HomeTeam":"Team"})),
                         (df[["AwayTeam","FTAG","HTAG"]].assign(Second_Half=lambda x: x["FTAG"]-x["HTAG"])[["AwayTeam","Second_Half"]].rename(columns={"AwayTeam":"Team"}))]).groupby("Team").mean()["Second_Half"]

# Map averages to matches
df["home_avg_1h"] = df["HomeTeam"].map(team_first).fillna(df["First_Half_Goals"].mean())
df["away_avg_1h"] = df["AwayTeam"].map(team_first).fillna(df["First_Half_Goals"].mean())
df["home_avg_2h"] = df["HomeTeam"].map(team_second).fillna(df["Second_Half_Goals"].mean())
df["away_avg_2h"] = df["AwayTeam"].map(team_second).fillna(df["Second_Half_Goals"].mean())

model_df = df.dropna(subset=["home_avg_1h","away_avg_1h","home_avg_2h","away_avg_2h"])
X = model_df[["home_avg_1h","away_avg_1h","home_avg_2h","away_avg_2h"]]
y = model_df["Higher_Scoring_Half"].copy()
mask = y != "Equal"
X = X[mask]; y = y[mask]

if len(y) < 20:
    st.warning("Not enough data to train a reliable model (need at least ~20 non-equal rows).")
else:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    st.subheader("Model evaluation on held-out data")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.write(pd.DataFrame(report).transpose())
    cm = confusion_matrix(y_test, y_pred)
    st.write("Confusion matrix (rows=true, cols=predicted)")
    st.write(cm)

    # Predict on all matches and show sample
    st.subheader("Sample predictions (first 10 rows)")
    preds = clf.predict(X)
    sample = model_df[["Date","League","HomeTeam","AwayTeam","HTHG","HTAG","FTHG","FTAG"]].copy().reset_index(drop=True)
    sample["Predicted_Higher_Half"] = preds
    st.dataframe(sample.head(10))

    # Download predictions
    csv = sample.to_csv(index=False).encode("utf-8")
    st.download_button("Download predictions CSV", csv, "predictions.csv", "text/csv")

st.write("----")
st.caption("App built by assistant — edit or extend features as needed. For help deploying to Streamlit Cloud, follow the instructions I provide.")