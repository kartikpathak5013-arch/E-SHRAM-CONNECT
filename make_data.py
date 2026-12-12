# make_data.py
# This file creates the dataset for our E-Shram Connect project.
# We could not find a public worker-job matching dataset (worker data is
# private), so we generated our own dataset (synthetic). Occupations,
# states and wage ranges are based on the kind of data in e-Shram / PLFS.
# NOTE: names, employers and mobile numbers are dummy (not real).

import pandas as pd
import random

random.seed(42)

N_WORKERS = 5000
N_JOBS = 1500
N_EMPLOYERS = 80
N_PAIRS = 20000

# occupation -> (skills needed, normal daily wage range in Rs)
occupations = {
    "Construction Worker": (["masonry", "painting", "loading", "plastering"], (500, 800)),
    "Electrician":         (["wiring", "repair", "fitting", "maintenance"], (600, 1000)),
    "Plumber":             (["pipe fitting", "repair", "maintenance", "fitting"], (550, 900)),
    "Carpenter":           (["woodwork", "furniture", "fitting", "polishing"], (550, 900)),
    "Driver":              (["driving", "loading", "navigation", "vehicle repair"], (500, 850)),
    "Farm Worker":         (["harvesting", "sowing", "irrigation", "loading"], (350, 600)),
    "Domestic Helper":     (["cleaning", "cooking", "child care", "washing"], (300, 550)),
    "Security Guard":      (["security", "night duty", "monitoring", "reporting"], (400, 700)),
    "Tailor":              (["stitching", "cutting", "embroidery", "alteration"], (400, 750)),
    "Welder":              (["welding", "cutting", "fabrication", "fitting"], (600, 1000)),
    "Painter":             (["painting", "polishing", "plastering", "wall putty"], (500, 850)),
    "Mechanic":            (["engine repair", "vehicle repair", "maintenance", "wiring"], (550, 950)),
    "Cook":                (["cooking", "cleaning", "washing", "kitchen help"], (400, 750)),
    "Delivery Rider":      (["driving", "navigation", "delivery", "loading"], (400, 800)),
    "Cleaner":             (["cleaning", "washing", "sweeping", "waste handling"], (300, 500)),
    "Mason":               (["masonry", "plastering", "tile work", "loading"], (550, 900)),
    "Warehouse Helper":    (["loading", "packing", "stock handling", "cleaning"], (350, 600)),
}

states = ["Delhi", "Uttar Pradesh", "Haryana", "Bihar", "Rajasthan", "Maharashtra", "Gujarat", "West Bengal"]

first_names = ["Ramesh", "Suresh", "Mahesh", "Rajesh", "Sunil", "Anil", "Vijay", "Ajay", "Deepak", "Manoj",
               "Sanjay", "Pankaj", "Rakesh", "Mohit", "Arun", "Ravi", "Kamal", "Imran", "Salman", "Irfan",
               "Sunita", "Geeta", "Savita", "Meena", "Kavita", "Rekha", "Pooja", "Anita", "Sita", "Laxmi",
               "Dinesh", "Naresh", "Mukesh", "Sachin", "Rohit", "Amit", "Vikas", "Rahul", "Shiv", "Gopal",
               "Neha", "Priya", "Sarita", "Kiran", "Seema", "Babita", "Rani", "Usha", "Poonam", "Asha"]
last_names = ["Kumar", "Singh", "Yadav", "Sharma", "Verma", "Gupta", "Prasad", "Khan", "Ali", "Mishra",
              "Chauhan", "Rawat", "Das", "Patel", "Meena", "Jha", "Pandey", "Thakur", "Saini", "Rathore",
              "Tiwari", "Shah", "Ansari", "Mandal", "Kushwaha"]
business_types = ["Constructions", "Traders", "Builders", "Enterprises", "Contractors", "Services", "Agro",
                  "Industries", "Logistics", "Tailors", "Securities", "Fabrication", "Motors", "Hotel",
                  "Home Services", "Warehousing"]


def make_name():
    return random.choice(first_names) + " " + random.choice(last_names)


def make_mobile():
    # dummy number: starts with 5 so it is not a real Indian mobile number
    return "5" + "".join(str(random.randint(0, 9)) for _ in range(9))


def make_wage(wage_range):
    # from 80% of low to 150% of high (wide range)
    low = int(wage_range[0] * 0.8)
    high = int(wage_range[1] * 1.5)
    return random.randint(low, high)


def skills_text(skill_list, how_many):
    chosen = random.sample(skill_list, how_many)
    return " ".join(s.replace(" ", "_") for s in chosen)


# ---------- employers ----------
employers = []
used = set()
while len(employers) < N_EMPLOYERS:
    emp_name = random.choice(last_names) + " " + random.choice(business_types)
    if emp_name in used:
        continue
    used.add(emp_name)
    employers.append({
        "employer_id": len(employers) + 1,
        "employer_name": emp_name,
        "employer_mobile": make_mobile(),
        "state": random.choice(states),
    })
employers_df = pd.DataFrame(employers)

# ---------- workers ----------
occ_names = list(occupations.keys())
workers = []
for i in range(1, N_WORKERS + 1):
    occ = random.choice(occ_names)
    skill_list, wage_range = occupations[occ]
    age = random.randint(18, 58)
    workers.append({
        "worker_id": i,
        "name": make_name(),
        "mobile": make_mobile(),
        "age": age,
        "state": random.choice(states),
        "occupation": occ,
        "skills": skills_text(skill_list, random.randint(2, 3)),
        "experience_years": random.randint(0, min(30, age - 18)),
        "expected_wage": make_wage(wage_range),
    })
workers_df = pd.DataFrame(workers)

# ---------- jobs (every job belongs to an employer) ----------
jobs = []
for j in range(1, N_JOBS + 1):
    occ = random.choice(occ_names)
    skill_list, wage_range = occupations[occ]
    emp = random.choice(employers)
    jobs.append({
        "job_id": j,
        "job_title": occ,
        "employer_name": emp["employer_name"],
        "employer_mobile": emp["employer_mobile"],
        "state": emp["state"],
        "required_skills": skills_text(skill_list, random.randint(2, 3)),
        "min_experience": random.randint(0, 8),
        "offered_wage": make_wage(wage_range),
    })
jobs_df = pd.DataFrame(jobs)

# ---------- worker-job pairs for the classifier ----------
# label = 1 (good match) if skills match, experience ok, wage is not
# too far from expected wage and (mostly) same state.
# Some noise is added so that the data is not perfect.
jobs_by_occ = {}
for job in jobs:
    jobs_by_occ.setdefault(job["job_title"], []).append(job)

pairs = []
for _ in range(N_PAIRS):
    w = random.choice(workers)
    # most of the time pick a job of same occupation so that we get enough matches
    if random.random() < 0.7:
        job = random.choice(jobs_by_occ[w["occupation"]])
    else:
        job = random.choice(jobs)

    common = len(set(w["skills"].split()) & set(job["required_skills"].split()))
    same_state = 1 if w["state"] == job["state"] else 0
    exp_gap = w["experience_years"] - job["min_experience"]
    wage_gap = job["offered_wage"] - w["expected_wage"]

    label = 0
    if common >= 2 and exp_gap >= 0 and wage_gap >= -100 and (same_state == 1 or random.random() < 0.4):
        label = 1
    elif common >= 2 and exp_gap >= 0 and wage_gap >= 0 and random.random() < 0.3:
        label = 1
    # noise: flip 4% labels
    if random.random() < 0.04:
        label = 1 - label

    pairs.append({
        "worker_id": w["worker_id"],
        "job_id": job["job_id"],
        "common_skills": common,
        "same_state": same_state,
        "exp_gap": exp_gap,
        "wage_gap": wage_gap,
        "worker_age": w["age"],
        "matched": label,
    })
pairs_df = pd.DataFrame(pairs)

workers_df.to_csv("workers.csv", index=False)
jobs_df.to_csv("jobs.csv", index=False)
employers_df.to_csv("employers.csv", index=False)
pairs_df.to_csv("pairs.csv", index=False)

print("workers:", workers_df.shape)
print("jobs:", jobs_df.shape)
print("employers:", employers_df.shape)
print("pairs:", pairs_df.shape)
print(pairs_df["matched"].value_counts())
print("wage range of jobs:", jobs_df["offered_wage"].min(), "to", jobs_df["offered_wage"].max())
