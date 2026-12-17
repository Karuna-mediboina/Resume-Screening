"""Core logic: text extraction, cleaning, skill extraction, TF-IDF matching."""
import io
import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = [
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "mysql", "postgresql",
    "mongodb", "html", "css", "react", "angular", "node.js", "django", "flask", "fastapi",
    "streamlit", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "data analysis", "data visualization", "data mining", "statistics",
    "tableau", "power bi", "excel", "git", "github", "docker", "kubernetes", "aws", "azure",
    "gcp", "linux", "rest api", "microservices", "ci/cd", "agile", "scrum", "spark",
    "hadoop", "weka", "tf-idf", "opencv", "matplotlib", "seaborn", "r", "go", "rust",
    "spring boot", "devops", "jenkins", "terraform", "selenium", "junit", "communication",
    "problem solving", "teamwork", "leadership",
]


def extract_text(filename: str, data: bytes) -> str:
    """Extract plain text from PDF, DOCX or TXT bytes."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    return data.decode("utf-8", errors="ignore")


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#./\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_skills(text: str) -> set:
    t = " " + clean_text(text) + " "
    found = set()
    for s in SKILLS:
        pattern = r"(?<![a-z0-9+#])" + re.escape(s) + r"(?![a-z0-9+#])"
        if re.search(pattern, t):
            found.add(s)
    return found


def extract_email(text: str) -> str:
    m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    return m.group(0) if m else ""


@dataclass
class MatchResult:
    name: str
    score: float
    skill_score: float
    final_score: float
    matched_skills: list = field(default_factory=list)
    missing_skills: list = field(default_factory=list)
    email: str = ""


def rank_resumes(job_description: str, resumes: dict, tfidf_weight: float = 0.7):
    """Rank resumes (name -> raw text) against a job description.

    final = tfidf_weight * cosine(TF-IDF) + (1 - tfidf_weight) * skill overlap
    """
    if not resumes:
        return []
    jd_clean = clean_text(job_description)
    names = list(resumes)
    docs = [clean_text(resumes[n]) for n in names]

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vec.fit_transform([jd_clean] + docs)
    sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()

    jd_skills = extract_skills(job_description)
    results = []
    for name, sim in zip(names, sims):
        rs = extract_skills(resumes[name])
        matched = sorted(jd_skills & rs)
        missing = sorted(jd_skills - rs)
        skill_score = len(matched) / len(jd_skills) if jd_skills else 0.0
        final = tfidf_weight * float(sim) + (1 - tfidf_weight) * skill_score
        results.append(MatchResult(name, float(sim), skill_score, final,
                                   matched, missing, extract_email(resumes[name])))
    return sorted(results, key=lambda r: r.final_score, reverse=True)
