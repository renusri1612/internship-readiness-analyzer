import streamlit as st
import pandas as pd
import joblib

# 1. Page Configuration Setup
st.set_page_config(
    page_title="AI Internship Readiness Analyzer",
    page_icon="🎯",
    layout="centered"
)

# 2. Load Model Artifacts
# Note: 'label_encoders.pkl' is no longer required due to One-Hot Encoding!
dt_model = joblib.load("internship_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")

# 3. Main Header Configuration UI
st.title("🎯 AI Internship Readiness Analyzer")
st.write(
    """
    Predict internship readiness using Machine Learning.
    Enter your profile details below and click **Analyze Profile**.
    """
)

# 4. Profile Attribute Inputs (Sliders, Selectboxes)
gpa = st.slider(
    "GPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.1
)

skills = st.selectbox(
    "Skills",
    [
        'R, Statistics',
        'Java, OOP',
        'C++, DSA',
        'C, Embedded',
        'Swift, iOS Dev',
        'HTML, CSS, JS',
        'Python, ML',
        'Python, NLP',
        'JavaScript, React',
        'Python, SQL, Tableau'
    ]
)

domain = st.selectbox(
    "Preferred Domain",
    [
        'Backend',
        'Mobile Dev',
        'Frontend',
        'Data Science',
        'AI/ML',
        'Cybersecurity',
        'Embedded Systems'
    ]
)

certification = st.selectbox(
    "Certifications",
    [
        'Git/GitHub',
        'Udemy Web Dev',
        'NPTEL AI',
        'Google Data Cert',
        'Coursera ML',
        'AI for Everyone',
        'AWS Cloud Pract',
        'Kaggle Competitions',
        'NPTEL DS',
        'Linux Essentials'
    ]
)

internships = st.number_input(
    "Internships Completed",
    min_value=0,
    max_value=5,
    value=0,
    step=1
)

hackathon = st.selectbox(
    "Hackathon Participation",
    ['Yes', 'No']
)

github_score = st.slider(
    "GitHub Profile Score (/10)",
    min_value=0.0,
    max_value=10.0,
    value=5.0,
    step=0.1
)

# 5. Application Execution Logic On Click Trigger
if st.button("Analyze Profile"):
    st.subheader("📋 Profile Summary")
    
    # Render interactive evaluation readout cards
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**GPA:** {gpa}")
        st.write(f"**Skills:** {skills}")
        st.write(f"**Preferred Domain:** {domain}")
        st.write(f"**Certification:** {certification}")
    with col2:
        st.write(f"**Internships Completed:** {internships}")
        st.write(f"**Hackathon Participation:** {hackathon}")
        st.write(f"**GitHub Profile Score:** {github_score}")

    # Step A: Package user selections into a raw DataFrame structure
    sample_df = pd.DataFrame([{
        'GPA': gpa,
        'Skills': skills,
        'Preferred Domain': domain,
        'Certifications': certification,
        'Internships Completed': internships,
        'Hackathon Participation': hackathon,
        'GitHub_Profile_Score': github_score
    }])
    
    # Step B: Map Binary strings explicitly to Numeric representations 
    sample_df['Hackathon Participation'] = sample_df['Hackathon Participation'].map({'Yes': 1, 'No': 0})
    
    # Step C: Isolate features and compute One-Hot encoded boolean frames
    categorical_cols = ['Skills', 'Preferred Domain', 'Certifications']
    sample_df_encoded = pd.get_dummies(sample_df, columns=categorical_cols)
    
    # Step D: Reindex to align structure array shapes to training array dimensions
    final_df = sample_df_encoded.reindex(columns=model_columns, fill_value=0)

    # Step E: Scale continuous metrics safely using pre-computed scaler settings
    final_df[['GPA', 'GitHub_Profile_Score']] = scaler.transform(final_df[['GPA', 'GitHub_Profile_Score']])

    # Step F: Evaluate and generate probability metric values from Random Forest model
    prob = dt_model.predict_proba(final_df)[0][1]
    ml_score = prob * 100

    # Calculate an explicit, reliable Profile Score based on raw achievements
    achievement_score = 0
    if gpa >= 8.5: achievement_score += 30
    elif gpa >= 7.0: achievement_score += 20
    else: achievement_score += 10
    
    if internships >= 2: achievement_score += 35
    elif internships == 1: achievement_score += 20
    
    if github_score >= 8.0: achievement_score += 25
    elif github_score >= 5.0: achievement_score += 15
    
    if hackathon == 'Yes': achievement_score += 10

    # Combine them: 40% ML Trend + 60% Verifiable Achievement Score
    readiness_score = round((ml_score * 0.40) + (achievement_score * 0.60))
    
    # Cap it between 0 and 100 safely
    readiness_score = min(max(readiness_score, 0), 100)

    # Step G: Map calculated model probabilities to Grade Groups
    if readiness_score >= 85:
        grade = "Excellent"
        color = "green"
    elif readiness_score >= 70:
        grade = "Good"
        color = "blue"
    elif readiness_score >= 50:
        grade = "Average"
        color = "orange"
    else:
        grade = "Needs Improvement"
        color = "red"

    # Display Readiness Metric Output UI elements
    st.subheader("📊 Profile Readiness Score")
    st.metric(label="Readiness Score", value=f"{readiness_score}%")
    st.progress(readiness_score / 100)
    st.markdown(f"Profile Status Grade Evaluation: **:{color}[{grade}]**")

    # Step H: Diagnostics Engine (Calculate Strengths & Weaknesses)
    st.subheader("💡 Rule-Based Insights")
    
    strengths = []
    weaknesses = []

    if gpa >= 8.5:
        strengths.append("Exceptional academic background performance (High GPA status).")
    elif gpa >= 7.0:
        strengths.append("Stable and standard academic foundation performance level.")
    else:
        weaknesses.append("Relatively lower academic GPA status; target expanding active project presence to compensate.")

    if internships >= 1:
        strengths.append(f"Possesses verifiable practical corporate workflow experience ({internships} completed).")
    else:
        weaknesses.append("Zero recorded corporate internship experience history.")

    if github_score >= 7.5:
        strengths.append("High developer interaction visibility index (Robust GitHub Score).")
    elif github_score < 5.0:
        weaknesses.append("Minimal open-source portfolio metrics; prioritize hosting your projects cleanly.")

    if hackathon == 'Yes':
        strengths.append("Active participant profile trait across competitive technical sprint environments (Hackathons).")

    # Render parsed Insights 
    col_str, col_weak = st.columns(2)
    with col_str:
        st.markdown("#### ✅ Core Strengths")
        if strengths:
            for s in strengths:
                st.write(f"✔️ {s}")
        else:
            st.write("No distinct primary strengths flagged yet. Target increasing technical metrics.")
            
    with col_weak:
        st.markdown("#### ⚠️ Growth Openings")
        if weaknesses:
            for w in weaknesses:
                st.write(f"❌ {w}")
        else:
            st.write("Excellent operational balance. No major vulnerabilities flagged.")

    # Step I: Profile Context-Driven Suggestions Output System
    suggestions = []
    if internships == 0:
        suggestions.append("Apply for open-source program contributions (e.g., GSoC) or local tech community fellowships.")
    if gpa < 7.5:
        suggestions.append("Boost specialized professional certifications to demonstrate skill level independent of university marks.")
    if github_score < 6.0:
        suggestions.append("Refactor source code layout files and implement structured README documents for your code repositories.")
        
    if skills == 'Python, ML':
        suggestions.append("Construct customized Machine Learning pipelines and participate actively in Kaggle platform tracks.")
    elif skills == 'JavaScript, React':
        suggestions.append("Deploy complete responsive full-stack cloud hosted interactive web application frameworks.")
    elif skills == 'Java, OOP':
        suggestions.append("Strengthen intermediate and advanced level Data Structures and Algorithms proficiency metrics.")

    st.subheader("📈 Custom Action items")
    if suggestions:
        for item in suggestions:
            st.write("👉", item)
    else:
        st.write("Outstanding foundational profile metrics. Maintain consistent execution path parameters.")

    # Step J: Map Skills to Targeted Career Tracks
    st.subheader("🚀 Recommended Target Path")
    career_map = {
        'Python, ML': "Machine Learning Engineer",
        'Python, NLP': "NLP Specialist Engineer",
        'Python, SQL, Tableau': "Data Analyst / Business Intelligence Specialist",
        'JavaScript, React': "Frontend Engineer / UI Developer",
        'HTML, CSS, JS': "Full-Stack Web Engineering Specialist",
        'Java, OOP': "Enterprise Systems Backend Developer",
        'C++, DSA': "Software Development Engineer (SDE / Core Systems)",
        'C, Embedded': "Embedded Systems Architecture Engineer",
        'Swift, iOS Dev': "Native iOS Application Engineer",
        'R, Statistics': "Statistical Modeling Data Scientist"
    }
    
    st.info(f"Based on your profile selections, your primary aligned track is **{career_map.get(skills, 'General Software Engineer')}**.")