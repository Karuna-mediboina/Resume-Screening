"""AI-Powered Resume Screening and Job Matching System (Streamlit UI)."""
import pandas as pd
import streamlit as st

from matcher import extract_skills, extract_text, rank_resumes

st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="wide")
st.title("📄 AI-Powered Resume Screening & Job Matching")
st.caption("TF-IDF + cosine similarity, combined with skill-overlap scoring.")

with st.sidebar:
    st.header("Settings")
    weight = st.slider("Weight on TF-IDF similarity", 0.0, 1.0, 0.7, 0.05,
                       help="Remaining weight goes to skill overlap with the job description.")
    threshold = st.slider("Shortlist threshold (final score)", 0.0, 1.0, 0.30, 0.05)
    top_n = st.number_input("Show top N", min_value=1, max_value=100, value=10)

col_jd, col_cv = st.columns(2)

with col_jd:
    st.subheader("1. Job description")
    jd_file = st.file_uploader("Upload JD (txt/pdf/docx)", type=["txt", "pdf", "docx"], key="jd")
    jd_text = st.text_area("...or paste it here", height=220)
    if jd_file is not None:
        jd_text = extract_text(jd_file.name, jd_file.getvalue())

with col_cv:
    st.subheader("2. Resumes")
    cv_files = st.file_uploader("Upload one or more resumes", type=["txt", "pdf", "docx"],
                                accept_multiple_files=True, key="cv")

if st.button("Rank candidates", type="primary"):
    if not jd_text.strip():
        st.warning("Please provide a job description.")
    elif not cv_files:
        st.warning("Please upload at least one resume.")
    else:
        resumes = {}
        for f in cv_files:
            try:
                text = extract_text(f.name, f.getvalue())
                if text.strip():
                    resumes[f.name] = text
                else:
                    st.warning(f"{f.name}: no extractable text (scanned PDF?). Skipped.")
            except Exception as e:  # noqa: BLE001
                st.warning(f"{f.name}: could not be read ({e}). Skipped.")

        results = rank_resumes(jd_text, resumes, tfidf_weight=weight)[: int(top_n)]
        if not results:
            st.error("No readable resumes.")
        else:
            jd_skills = sorted(extract_skills(jd_text))
            st.info("Skills detected in JD: " + (", ".join(jd_skills) or "none from the built-in list"))

            df = pd.DataFrame([{
                "Rank": i + 1,
                "Candidate": r.name,
                "Final score": round(r.final_score, 3),
                "TF-IDF similarity": round(r.score, 3),
                "Skill match": f"{len(r.matched_skills)}/{len(r.matched_skills) + len(r.missing_skills)}",
                "Status": "Shortlisted" if r.final_score >= threshold else "Not shortlisted",
                "Email": r.email,
            } for i, r in enumerate(results)])

            st.subheader("Ranking")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.bar_chart(df.set_index("Candidate")["Final score"])
            st.download_button("Download results (CSV)", df.to_csv(index=False).encode(),
                               "ranking.csv", "text/csv")

            st.subheader("Skill gap per candidate")
            for r in results:
                with st.expander(f"{r.name}  —  {r.final_score:.2f}"):
                    st.markdown("**Matched:** " + (", ".join(r.matched_skills) or "—"))
                    st.markdown("**Missing:** " + (", ".join(r.missing_skills) or "—"))
