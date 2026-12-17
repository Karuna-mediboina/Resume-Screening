# AI-Powered Resume Screening and Job Matching System

Ranks resumes against a job description using **TF-IDF + cosine similarity**, blended with a
**skill-overlap score**, and shows a per-candidate skill gap. Built with Python and Streamlit.

## How it works
1. Extract text from PDF / DOCX / TXT resumes and the job description.
2. Clean text (lowercase, strip URLs/emails/punctuation).
3. Vectorize with TF-IDF (unigrams + bigrams, English stop words, sublinear TF).
4. Cosine similarity between the JD vector and each resume vector.
5. Extract skills from a keyword list; skill score = matched JD skills / total JD skills.
6. `final = w * cosine + (1 - w) * skill_score` (w adjustable in the sidebar, default 0.7).
7. Rank, apply a shortlist threshold, show matched/missing skills, export CSV.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Try it with the files in `sample_data/`.

## Files
- `matcher.py` – extraction, cleaning, skill detection, ranking
- `app.py` – Streamlit interface
- `sample_data/` – example JD and resumes

## Limitations / ideas
- Skill list is a fixed vocabulary; extend `SKILLS` or use spaCy NER / embeddings (e.g. sentence-transformers).
- Scanned PDFs need OCR (e.g. pytesseract).
- Scores are a screening aid, not a hiring decision; review for bias before real use.
