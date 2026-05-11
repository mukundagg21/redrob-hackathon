"""
Redrob AI Campus Hackathon — Resume Matching Engine
=====================================================
Matches 10 student resumes against 3 job descriptions using
TF-IDF vectors and cosine similarity.

Improvements over v1:
  - Error handling with try/except at every stage
  - Input validation for resumes and JDs
  - Explicit tie-breaking (score desc → name asc)
  - Descriptive names, docstrings, type hints
  - Efficient data structures (sets for O(1) lookups)
"""

import math
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# SKILL ALIASES  (exactly as provided — do not modify)
# ─────────────────────────────────────────────────────────────────────────────
SKILL_ALIASES: dict[str, str] = {
    # Languages
    "python": "python",         "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp",               "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    # ML / Data
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning",              "sklearn": "machine_learning",
    "deeplearning": "deep_learning",       "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",            "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",      "data visualization": "data_visualization",
    "data viz": "data_visualization",      "matplotlib": "data_visualization",
    "tableau": "data_visualization",       "power-bi": "data_visualization",
    "power bi": "data_visualization",      "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",
    # Web — Frontend
    "react": "react",   "reacts": "react",  "reactjs": "react",
    "vue": "vue",       "vue.js": "vue",    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css",
    "html": "html_css",     "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",
    # Web — Backend
    "node.js": "nodejs",    "nodejs": "nodejs",  "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api",       "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    # Databases
    "sql": "sql",
    "mysql": "mysql",       "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",
    # DevOps / Cloud
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd",           "cicd": "ci_cd",            "ci cd": "ci_cd",
    "aws": "aws",
    # Mobile
    "android": "android",
    "firebase": "firebase",
    # CS Fundamentals
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    # Design
    "ui/ux": "ui_ux", "ui ux": "ui_ux",
    "figma": "figma",
}

# Pre-sort multi-token keys longest-first so they are matched before
# their sub-tokens (e.g. "spring boot" before "spring").
_MULTI_TOKEN_KEYS: list[str] = sorted(
    [k for k in SKILL_ALIASES if " " in k or "/" in k or "-" in k],
    key=len,
    reverse=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# RAW DATA
# ─────────────────────────────────────────────────────────────────────────────
RESUMES: list[tuple[str, str]] = [
    ("Arjun Sharma",    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"),
    ("Priya Nair",      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"),
    ("Rahul Gupta",     "Java, Spring Boot, MySql, Microservices, Docker, kubernates"),
    ("Sneha Patel",     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"),
    ("Vikram Singh",    "C++, Algoritms, Data Structure, competitive programming, python"),
    ("Ananya Krishnan", "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"),
    ("Karan Mehta",     "Python, Sklearn, XGboost, feature engineering, SQL, tableau"),
    ("Deepika Rao",     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"),
    ("Aditya Kumar",    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"),
    ("Meera Iyer",      "python, R, statistics, ML, regression, clustering, Power-BI"),
]

JDS: list[tuple[str, str, str, str]] = [
    ("JD-1", "Kakao",  "ML Engineer",
     "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, "
     "Data Visualization, NLP, BERT, Feature Engineering, Statistics"),
    ("JD-2", "Naver",  "Backend Engineer",
     "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, "
     "REST API, CI/CD, Redis"),
    ("JD-3", "Line",   "Frontend Engineer",
     "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, "
     "Node.js, GraphQL, Redux, Jest, AWS"),
]

# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def validate_resumes(resumes: list[tuple[str, str]]) -> None:
    """Raise ValueError if resume data is malformed."""
    if not resumes:
        raise ValueError("Resume list is empty.")
    for idx, entry in enumerate(resumes):
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Resume #{idx + 1}: expected (name, skills) tuple, got {entry!r}")
        name, skills = entry
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Resume #{idx + 1}: name must be a non-empty string.")
        if not isinstance(skills, str) or not skills.strip():
            raise ValueError(f"Resume '{name}': skills must be a non-empty string.")


def validate_jds(jds: list[tuple[str, str, str, str]]) -> None:
    """Raise ValueError if JD data is malformed."""
    if not jds:
        raise ValueError("JD list is empty.")
    for idx, entry in enumerate(jds):
        if not isinstance(entry, tuple) or len(entry) != 4:
            raise ValueError(
                f"JD #{idx + 1}: expected (id, company, role, skills) tuple."
            )
        jd_id, company, role, skills = entry
        for field_name, field_val in [
            ("id", jd_id), ("company", company),
            ("role", role), ("skills", skills),
        ]:
            if not isinstance(field_val, str) or not field_val.strip():
                raise ValueError(
                    f"JD #{idx + 1}: '{field_name}' must be a non-empty string."
                )


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 & 2 — NORMALIZE + DEDUPLICATE
# ─────────────────────────────────────────────────────────────────────────────
def normalize_and_deduplicate(raw_skills: str) -> list[str]:
    """
    Split a comma-separated skill string, apply alias mapping, and deduplicate.

    Multi-token keys (e.g. "spring boot", "ci/cd") are matched before
    single-token keys to avoid partial mis-matches.

    Parameters
    ----------
    raw_skills : str
        Comma-separated raw skill string (may contain typos).

    Returns
    -------
    list[str]
        Ordered, deduplicated list of canonical skill names.

    Raises
    ------
    TypeError
        If raw_skills is not a string.
    """
    if not isinstance(raw_skills, str):
        raise TypeError(f"Expected str for raw_skills, got {type(raw_skills).__name__!r}")

    tokens: list[str] = [t.strip().lower() for t in raw_skills.split(",") if t.strip()]

    canonical_skills: list[str] = []
    seen: set[str] = set()          # O(1) duplicate check

    for token in tokens:
        canonical: Optional[str] = None

        # 1. Try multi-token keys first (longest match wins)
        for multi_key in _MULTI_TOKEN_KEYS:
            if token == multi_key:
                canonical = SKILL_ALIASES[multi_key]
                break

        # 2. Fall back to single-token lookup
        if canonical is None:
            canonical = SKILL_ALIASES.get(token)

        # 3. Keep only known, non-duplicate skills
        if canonical is not None and canonical not in seen:
            seen.add(canonical)
            canonical_skills.append(canonical)

    return canonical_skills


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — BUILD SHARED VOCABULARY
# ─────────────────────────────────────────────────────────────────────────────
def build_vocabulary(all_normalized_skills: list[list[str]]) -> list[str]:
    """
    Build a sorted, deduplicated vocabulary from all resume skill lists.

    Parameters
    ----------
    all_normalized_skills : list of lists
        One inner list per resume, containing canonical skill names.

    Returns
    -------
    list[str]
        Alphabetically sorted vocabulary shared across all resumes.
    """
    if not all_normalized_skills:
        raise ValueError("Cannot build vocabulary from an empty skill list.")

    vocab_set: set[str] = set()
    for skills in all_normalized_skills:
        vocab_set.update(skills)

    if not vocab_set:
        raise ValueError("Vocabulary is empty — no skills were successfully normalized.")

    return sorted(vocab_set)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — TF-IDF VECTORS FOR RESUMES
# ─────────────────────────────────────────────────────────────────────────────
def compute_tfidf_vectors(
    normalized_resumes: list[list[str]],
    vocab: list[str],
) -> list[list[float]]:
    """
    Compute TF-IDF vectors for every resume.

    TF  = 1 / N          (N = unique skills in the resume, after dedup)
    IDF = ln(10 / df)    (df = number of resumes containing the skill)
    TF-IDF = TF × IDF

    Parameters
    ----------
    normalized_resumes : list of lists
        Deduplicated canonical skill lists, one per resume.
    vocab : list[str]
        Shared sorted vocabulary.

    Returns
    -------
    list[list[float]]
        TF-IDF matrix: one vector per resume, aligned to vocab order.
    """
    total_docs: int = len(normalized_resumes)   # = 10

    # Precompute document frequency using sets for O(1) membership tests
    skill_sets: list[set[str]] = [set(skills) for skills in normalized_resumes]

    # df[skill] = number of resumes that contain skill
    doc_freq: dict[str, int] = {
        skill: sum(1 for s in skill_sets if skill in s)
        for skill in vocab
    }

    tfidf_matrix: list[list[float]] = []

    for skills, skill_set in zip(normalized_resumes, skill_sets):
        num_unique_skills: int = len(skills)
        if num_unique_skills == 0:
            # Edge case: resume has no recognized skills → zero vector
            tfidf_matrix.append([0.0] * len(vocab))
            continue

        tf: float = 1.0 / num_unique_skills     # same for every skill (post-dedup)

        vector: list[float] = []
        for skill in vocab:
            if skill in skill_set:
                df_val: int = doc_freq[skill]
                if df_val == 0:
                    raise ValueError(f"Document frequency for '{skill}' is 0 — impossible.")
                idf: float = math.log(total_docs / df_val)   # ln, no smoothing
                vector.append(tf * idf)
            else:
                vector.append(0.0)

        tfidf_matrix.append(vector)

    return tfidf_matrix


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — JD BINARY VECTORS
# ─────────────────────────────────────────────────────────────────────────────
def build_jd_binary_vector(jd_skills_raw: str, vocab: list[str]) -> list[int]:
    """
    Build a binary vector for a JD over the shared vocabulary.

    Parameters
    ----------
    jd_skills_raw : str
        Comma-separated required + preferred skills for the JD.
    vocab : list[str]
        Shared sorted vocabulary.

    Returns
    -------
    list[int]
        1 if the canonical skill appears in the JD, 0 otherwise.
    """
    jd_skill_set: set[str] = set(normalize_and_deduplicate(jd_skills_raw))
    return [1 if skill in jd_skill_set else 0 for skill in vocab]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — COSINE SIMILARITY
# ─────────────────────────────────────────────────────────────────────────────
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two equal-length vectors.

    Cosine(A, B) = (A · B) / (|A| × |B|)

    Returns 0.0 if either vector is the zero vector.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector length mismatch: {len(vec_a)} vs {len(vec_b)}"
        )

    dot_product: float = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a: float = math.sqrt(sum(a * a for a in vec_a))
    norm_b: float = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def rank_candidates(
    names: list[str],
    tfidf_matrix: list[list[float]],
    jd_vector: list[int],
    top_n: int = 3,
) -> list[tuple[str, float]]:
    """
    Rank candidates by cosine similarity against a JD vector.

    Tie-breaking rule: equal scores → alphabetical order by name (A → Z).

    Parameters
    ----------
    names : list[str]
    tfidf_matrix : list of vectors
    jd_vector : binary JD vector
    top_n : int
        Number of top candidates to return.

    Returns
    -------
    list of (name, score) tuples, length = top_n.
    """
    scores: list[tuple[str, float]] = [
        (name, cosine_similarity(resume_vec, jd_vector))
        for name, resume_vec in zip(names, tfidf_matrix)
    ]

    # Primary sort: descending score; secondary: ascending name (tie-break)
    scores.sort(key=lambda x: (-round(x[1], 10), x[0]))

    return scores[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _section(title: str) -> None:
    print(f"\n{'=' * 62}")
    print(f"  {title}")
    print(f"{'=' * 62}")


def print_normalized_skills(names: list[str], normalized: list[list[str]]) -> None:
    _section("STEP 1-2 — NORMALIZED & DEDUPLICATED SKILLS")
    for name, skills in zip(names, normalized):
        print(f"  {name:<22} ({len(skills):2d} skills): {skills}")


def print_vocabulary(vocab: list[str]) -> None:
    _section(f"STEP 3 — SHARED VOCABULARY  ({len(vocab)} skills)")
    for i, skill in enumerate(vocab):
        print(f"  {i + 1:2d}. {skill}")


def print_tfidf_vectors(
    names: list[str],
    normalized: list[list[str]],
    tfidf_matrix: list[list[float]],
    vocab: list[str],
) -> None:
    _section("STEP 4 — TF-IDF VECTORS  (non-zero entries only)")
    for name, skills, vec in zip(names, normalized, tfidf_matrix):
        non_zero = {vocab[i]: round(vec[i], 4) for i in range(len(vocab)) if vec[i] > 0}
        print(f"  {name:<22}: {non_zero}")


def print_results(results: list[tuple[str, str, str, list[tuple[str, float]]]]) -> None:
    _section("FINAL RESULTS")
    for jd_id, company, role, top3 in results:
        ranked = ", ".join(f"{name}({score:.2f})" for name, score in top3)
        print(f"\n  {jd_id} — {company} ({role})")
        print(f"  {ranked}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(
    resumes: list[tuple[str, str]],
    jds: list[tuple[str, str, str, str]],
    top_n: int = 3,
) -> None:
    """
    Full end-to-end pipeline:
      validate → normalize → vocabulary → TF-IDF → JD vectors → rank → print
    """

    # ── Validate inputs ───────────────────────────────────────────────────────
    try:
        validate_resumes(resumes)
        validate_jds(jds)
    except ValueError as exc:
        print(f"[VALIDATION ERROR] {exc}")
        return

    names: list[str] = [r[0] for r in resumes]

    # ── Normalize & deduplicate ───────────────────────────────────────────────
    try:
        normalized_resumes: list[list[str]] = [
            normalize_and_deduplicate(raw_skills)
            for _, raw_skills in resumes
        ]
    except (TypeError, Exception) as exc:
        print(f"[NORMALIZATION ERROR] {exc}")
        return

    print_normalized_skills(names, normalized_resumes)

    # ── Build shared vocabulary ───────────────────────────────────────────────
    try:
        vocab: list[str] = build_vocabulary(normalized_resumes)
    except ValueError as exc:
        print(f"[VOCABULARY ERROR] {exc}")
        return

    print_vocabulary(vocab)

    # ── Compute TF-IDF vectors ────────────────────────────────────────────────
    try:
        tfidf_matrix: list[list[float]] = compute_tfidf_vectors(
            normalized_resumes, vocab
        )
    except (ValueError, Exception) as exc:
        print(f"[TF-IDF ERROR] {exc}")
        return

    print_tfidf_vectors(names, normalized_resumes, tfidf_matrix, vocab)

    # ── Build JD vectors & rank ───────────────────────────────────────────────
    all_results = []
    for jd_id, company, role, jd_skills_raw in jds:
        try:
            jd_vector: list[int] = build_jd_binary_vector(jd_skills_raw, vocab)
            top_candidates = rank_candidates(names, tfidf_matrix, jd_vector, top_n)
            all_results.append((jd_id, company, role, top_candidates))
        except (ValueError, Exception) as exc:
            print(f"[RANKING ERROR for {jd_id}] {exc}")

    print_results(all_results)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_pipeline(RESUMES, JDS, top_n=3)
