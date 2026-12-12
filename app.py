# app.py - website for E-Shram Connect (made using Streamlit)
# run using:  python -m streamlit run app.py

import os
import datetime
import streamlit as st
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="E-Shram Connect", page_icon="🛠️")

# loading data and model
jobs = pd.read_csv("jobs.csv", dtype={"employer_mobile": str})
workers = pd.read_csv("workers.csv", dtype={"mobile": str})
results = pd.read_csv("model_results.csv")
model = pickle.load(open("model.pkl", "rb"))

FEATURES = ["common_skills", "same_state", "exp_gap", "wage_gap", "worker_age"]


# ---------- small helper functions ----------
def save_row(file_name, row):
    # adds one row to a csv file (creates the file if it is not there)
    new = pd.DataFrame([row])
    if os.path.exists(file_name):
        old = pd.read_csv(file_name, dtype=str)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(file_name, index=False)


def skill_similarity(text, other_texts):
    # TF-IDF + cosine similarity between one skill text and many skill texts
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(other_texts)
    one = vec.transform([text])
    return cosine_similarity(one, matrix)[0]


def show_skills(text):
    return text.replace("_", " ").replace(" ", ", ")


page = st.sidebar.selectbox("Menu", ["Home", "Find Jobs (Worker)", "Hire Workers (Employer)",
                                      "Hired List", "Model Performance", "Dataset"])

# ---------------- Home ----------------
if page == "Home":
    st.title("E-Shram Connect")
    st.write("A job matching system for unorganised sector workers using Machine Learning.")
    st.write("Many workers in India do not get jobs that match their skills. "
             "This project recommends the best jobs to a worker using his skills, "
             "state, experience and expected wage. An employer can also search "
             "the best workers for a job and hire them.")
    st.subheader("Team")
    st.write("Kamal Singh, Kartik Pathak, Deepak Kumar, Abhay Kumar, Vaibhav Vashishth")
    col1, col2, col3 = st.columns(3)
    col1.metric("Workers in dataset", len(workers))
    col2.metric("Jobs in dataset", len(jobs))
    col3.metric("Employers", jobs["employer_name"].nunique())
    st.caption("Note: dataset is synthetic. Names and mobile numbers are dummy.")

# ---------------- Find Jobs (worker side) ----------------
elif page == "Find Jobs (Worker)":
    st.title("Find Jobs")

    name = st.text_input("Your name")
    mobile = st.text_input("Your mobile number (10 digits)")
    all_skills = sorted(set(" ".join(jobs["required_skills"]).split()))
    skills = st.multiselect("Select your skills", all_skills)
    state = st.selectbox("State", sorted(jobs["state"].unique()))
    age = st.number_input("Age", 18, 60, 25)
    exp = st.number_input("Experience (years)", 0, 40, 2)
    wage = st.number_input("Minimum expected daily wage (Rs)", 200, 3000, 500)
    wage_range = st.slider("Show jobs in this salary range (Rs per day)", 200, 2000, (300, 1500))

    if st.button("Show jobs"):
        st.session_state["searched"] = True

    if st.session_state.get("searched"):
        if len(skills) == 0:
            st.warning("Please select at least one skill")
        else:
            result = jobs.copy()

            # step 1: skill similarity (TF-IDF + cosine similarity)
            result["skill_score"] = skill_similarity(" ".join(skills), result["required_skills"])

            # step 2: features for the ML model
            result["common_skills"] = [len(set(s.split()) & set(skills)) for s in result["required_skills"]]
            result["same_state"] = (result["state"] == state).astype(int)
            result["exp_gap"] = exp - result["min_experience"]
            result["wage_gap"] = result["offered_wage"] - wage
            result["worker_age"] = age
            result["match_probability"] = model.predict_proba(result[FEATURES])[:, 1]

            # we only keep jobs which have at least 1 common skill
            # and which are inside the selected salary range
            result = result[result["common_skills"] >= 1]
            result = result[(result["offered_wage"] >= wage_range[0]) & (result["offered_wage"] <= wage_range[1])]

            # step 3: final score (skill similarity matters more)
            result["final_score"] = 0.6 * result["skill_score"] + 0.4 * result["match_probability"]
            # if two jobs have the same score, the job with higher wage comes first
            top = result.sort_values(["final_score", "offered_wage"], ascending=[False, False]).head(5)

            if len(top) == 0:
                st.info("No job found for these skills and salary range. Try a different salary range or skills.")
            else:
                st.subheader("Top 5 recommended jobs")
                show = top[["job_id", "job_title", "employer_name", "employer_mobile", "state",
                            "required_skills", "min_experience", "offered_wage"]].copy()
                show["required_skills"] = show["required_skills"].apply(show_skills)
                show["your matching skills"] = [", ".join(sorted(set(r.split()) & set(skills))).replace("_", " ")
                                                for r in top["required_skills"]]
                show["match %"] = (top["final_score"] * 100).round(1)
                st.write(str(len(result)) + " jobs found, showing the best 5.")
                st.dataframe(show.reset_index(drop=True))

                st.subheader("Apply for a job")
                job_choice = st.selectbox("Select job id", list(top["job_id"]))
                if st.button("Apply"):
                    if name.strip() == "" or len(mobile) != 10 or not mobile.isdigit():
                        st.error("Please enter your name and a 10 digit mobile number above.")
                    else:
                        row = jobs[jobs["job_id"] == job_choice].iloc[0]
                        save_row("applications.csv", {
                            "job_id": job_choice, "job_title": row["job_title"],
                            "employer_name": row["employer_name"],
                            "worker_name": name, "worker_mobile": mobile,
                            "date": datetime.date.today().strftime("%d-%m-%Y")})
                        st.success("Applied! The employer " + row["employer_name"] +
                                   " can contact you on " + mobile + ".")

# ---------------- Hire Workers (employer side) ----------------
elif page == "Hire Workers (Employer)":
    st.title("Hire Workers")
    st.write("Select a job and see the best matching workers.")

    job_list = [str(r["job_id"]) + " - " + r["job_title"] + " (" + r["employer_name"] + ", " + r["state"] + ")"
                for _, r in jobs.iterrows()]
    choice = st.selectbox("Select job", job_list)
    job_id = int(choice.split(" - ")[0])
    job = jobs[jobs["job_id"] == job_id].iloc[0]

    st.write("Required skills:", show_skills(job["required_skills"]),
             "| Minimum experience:", job["min_experience"], "years",
             "| Wage offered: Rs", job["offered_wage"])
    only_state = st.checkbox("Show only workers from " + job["state"])

    cand = workers.copy()
    cand["skill_score"] = skill_similarity(job["required_skills"], cand["skills"])
    job_skills = set(job["required_skills"].split())
    cand["common_skills"] = [len(set(s.split()) & job_skills) for s in cand["skills"]]
    cand["same_state"] = (cand["state"] == job["state"]).astype(int)
    cand["exp_gap"] = cand["experience_years"] - job["min_experience"]
    cand["wage_gap"] = job["offered_wage"] - cand["expected_wage"]
    cand["worker_age"] = cand["age"]
    cand["match_probability"] = model.predict_proba(cand[FEATURES])[:, 1]

    cand = cand[cand["common_skills"] >= 1]
    if only_state:
        cand = cand[cand["same_state"] == 1]
    cand["final_score"] = 0.6 * cand["skill_score"] + 0.4 * cand["match_probability"]
    # if two workers have the same score, the one with more experience comes first
    top = cand.sort_values(["final_score", "experience_years"], ascending=[False, False]).head(10)

    if len(top) == 0:
        st.info("No matching worker found.")
    else:
        st.subheader("Top 10 matching workers")
        show = top[["worker_id", "name", "mobile", "state", "skills", "experience_years", "expected_wage"]].copy()
        show["matching skills"] = [", ".join(sorted(set(r.split()) & job_skills)).replace("_", " ")
                                   for r in top["skills"]]
        show["skills"] = show["skills"].apply(show_skills)
        show["match %"] = (top["final_score"] * 100).round(1)
        st.write(str(len(cand)) + " workers found, showing the best 10.")
        st.dataframe(show.reset_index(drop=True))

        st.subheader("Hire a worker")
        worker_names = [str(r["worker_id"]) + " - " + r["name"] for _, r in top.iterrows()]
        pick = st.selectbox("Select worker", worker_names)
        if st.button("Hire"):
            wid = int(pick.split(" - ")[0])
            w = workers[workers["worker_id"] == wid].iloc[0]
            already = False
            if os.path.exists("hires.csv"):
                old = pd.read_csv("hires.csv", dtype=str)
                already = len(old[(old["job_id"] == str(job_id)) & (old["worker_id"] == str(wid))]) > 0
            if already:
                st.warning(w["name"] + " is already hired for this job.")
            else:
                save_row("hires.csv", {
                    "job_id": job_id, "job_title": job["job_title"], "employer_name": job["employer_name"],
                    "worker_id": wid, "worker_name": w["name"], "worker_mobile": w["mobile"],
                    "wage": job["offered_wage"], "date": datetime.date.today().strftime("%d-%m-%Y")})
                st.success(w["name"] + " is hired. Contact: " + w["mobile"])

    # applications received for this job
    if os.path.exists("applications.csv"):
        apps = pd.read_csv("applications.csv", dtype=str)
        apps = apps[apps["job_id"] == str(job_id)]
        if len(apps) > 0:
            st.subheader("Workers who applied for this job")
            st.dataframe(apps[["worker_name", "worker_mobile", "date"]].reset_index(drop=True))

# ---------------- Hired List ----------------
elif page == "Hired List":
    st.title("Hired List")
    if os.path.exists("hires.csv"):
        st.dataframe(pd.read_csv("hires.csv", dtype={"worker_mobile": str}))
    else:
        st.info("No one is hired yet.")

# ---------------- Model Performance ----------------
elif page == "Model Performance":
    st.title("Model Performance")
    st.write("We trained 3 models and compared them on test data (20% of data).")
    st.dataframe(results)
    st.bar_chart(results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score"]], stack=False)

# ---------------- Dataset ----------------
else:
    st.title("Dataset")
    st.subheader("Workers")
    st.dataframe(workers.head(20))
    st.subheader("Jobs")
    st.dataframe(jobs.head(20))
