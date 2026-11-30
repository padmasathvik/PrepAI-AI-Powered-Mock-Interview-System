# modules/bert_engine.py
# Fixed:
#   - 5 reference answers per field (was 1) = much higher accuracy
#   - Calibrated score scaling [0.2-0.85] → [1-10] (was raw cosine * 10)
#   - Penalty for short answers and filler words
#   - Added DevOps field reference answers

import re
from sentence_transformers import SentenceTransformer, util

# ── LOAD MODEL ONCE ───────────────────────────────────
print("Loading BERT model...")
bert_model = SentenceTransformer("all-MiniLM-L6-v2")
print("BERT model loaded!")


# ── REFERENCE ANSWER POOLS ────────────────────────────
# 5 references per field — top-2 average used for stable scoring

REFERENCE_ANSWERS = {
    "Software Engineer": [
        "A good software engineer understands data structures like arrays, linked lists, trees, graphs and hash maps, and knows their time and space complexity for choosing the right one.",
        "Object-oriented programming uses encapsulation, inheritance, polymorphism and abstraction to build modular, reusable, and maintainable code.",
        "System design involves designing scalable distributed systems, choosing databases, implementing caching with Redis, load balancing, and building RESTful APIs.",
        "Software development best practices include writing unit tests, code reviews, version control with Git, CI/CD pipelines, SOLID principles and agile methodology.",
        "Databases include relational databases like MySQL and PostgreSQL with SQL queries, and NoSQL databases like MongoDB for flexible document storage."
    ],
    "Data Analyst": [
        "SQL skills include writing complex queries with JOINs, subqueries, window functions, GROUP BY and CTEs for data analysis and reporting.",
        "Python data analysis uses Pandas for data manipulation, NumPy for numerical computing, and Matplotlib or Seaborn for data visualisation.",
        "Statistical analysis includes hypothesis testing, p-values, confidence intervals, regression analysis, and A/B testing for business decisions.",
        "Data visualisation tools like Tableau or Power BI create dashboards that communicate insights clearly to both technical and business stakeholders.",
        "The data analysis process includes understanding the business problem, collecting and cleaning data, exploratory analysis, building models, and presenting findings."
    ],
    "HR / Behavioral": [
        "I handle conflicts by listening to all parties, understanding different perspectives, finding common ground and reaching a mutually acceptable resolution through open communication.",
        "I prioritise tasks using importance and urgency frameworks, communicate proactively about deadlines, and break large projects into manageable steps.",
        "Leadership means setting clear goals, motivating team members, delegating effectively, providing feedback and creating an inclusive environment for everyone to contribute.",
        "When facing failure I take responsibility, analyse what went wrong, learn from the experience, and implement changes to prevent similar issues in the future.",
        "I am a collaborative team player who communicates openly, supports colleagues, resolves conflicts professionally and puts the team's success above personal recognition."
    ],
    "DevOps Engineer": [
        "Docker containers package applications with all dependencies for consistent deployment, while Kubernetes orchestrates containers at scale with auto-scaling and self-healing.",
        "CI/CD pipelines using GitHub Actions or Jenkins automate testing, building and deploying code to production safely with rollback capabilities.",
        "Infrastructure as Code using Terraform or Ansible manages cloud resources on AWS, GCP or Azure in a reproducible, version-controlled way.",
        "Monitoring with Prometheus and Grafana tracks metrics, ELK stack aggregates logs, and alerting systems provide proactive incident response.",
        "Linux administration includes shell scripting, process management, networking, security hardening, performance tuning and troubleshooting production issues."
    ]
}

# Common filler words that reduce answer quality
FILLER_WORDS = {
    "um", "uh", "like", "you know", "basically", "actually",
    "literally", "so yeah", "i mean", "kind of", "sort of"
}


# ── MAIN SCORING FUNCTION ─────────────────────────────
def get_similarity_score(candidate_answer, interview_type, question=None):
    """
    Calculate semantic similarity between candidate answer and reference answers.
    Returns score 1-10 with feedback.
    """
    if not candidate_answer or len(candidate_answer.strip()) < 5:
        return {
            "similarity_score" : 1,
            "feedback"         : "No answer was provided.",
            "answer_length"    : 0
        }

    # Get reference answers for this field
    refs = REFERENCE_ANSWERS.get(
        interview_type,
        REFERENCE_ANSWERS["Software Engineer"]
    )

    try:
        answer_emb = bert_model.encode(candidate_answer, convert_to_tensor=True)
        ref_embs   = bert_model.encode(refs, convert_to_tensor=True)

        # Cosine similarity against all references
        sims = util.cos_sim(answer_emb, ref_embs)[0].tolist()

        # Use average of top 2 for stable score
        top2     = sorted(sims, reverse=True)[:2]
        raw_sim  = sum(top2) / len(top2)

    except Exception as e:
        print(f"❌ BERT encoding error: {e}")
        raw_sim = 0.4

    # ── Scale cosine similarity → score 1-10 ──────────
    # Calibrated: cosine 0.20 → score 1, cosine 0.85 → score 10
    scaled     = (raw_sim - 0.20) / (0.85 - 0.20)
    scaled     = max(0.0, min(1.0, scaled))
    bert_score = round(1 + scaled * 9, 1)

    # ── Answer quality adjustments ────────────────────
    word_count   = len(candidate_answer.split())
    lower_answer = candidate_answer.lower()
    filler_count = sum(1 for fw in FILLER_WORDS if fw in lower_answer)

    # Penalise very short answers
    if word_count < 15:
        bert_score = max(1.0, bert_score - 2.5)
    elif word_count < 30:
        bert_score = max(1.0, bert_score - 1.0)

    # Small penalty for excessive filler words
    if filler_count >= 5:
        bert_score = max(1.0, bert_score - 1.0)
    elif filler_count >= 3:
        bert_score = max(1.0, bert_score - 0.5)

    bert_score = round(min(10.0, max(1.0, bert_score)), 1)

    # ── Feedback ──────────────────────────────────────
    feedback = get_bert_feedback(bert_score, candidate_answer)

    print(f"📊 BERT: {bert_score}/10 (sim={raw_sim:.3f}, words={word_count})")

    return {
        "similarity_score" : bert_score,
        "feedback"         : feedback,
        "answer_length"    : word_count
    }


def get_bert_feedback(score, answer):
    """Generate feedback based on similarity score and answer length."""
    word_count = len(answer.split())

    if word_count < 10:
        return "Your answer was too short. Try to elaborate more with specific details."
    elif score >= 8:
        return "Excellent! Your answer was highly relevant and comprehensive."
    elif score >= 6:
        return "Good answer! You covered the main points well."
    elif score >= 4:
        return "Average answer. Try to include more specific details and key terms."
    else:
        return "Your answer needs improvement. Focus on key concepts related to the question."


def analyze_all_answers(questions, answers, interview_type):
    """Analyze all answers from the interview. Used for batch analysis."""
    results = []

    for i, (question, answer) in enumerate(zip(questions, answers)):
        print(f"Analyzing answer {i+1}...")
        result = get_similarity_score(answer, interview_type, question)
        result["question"] = question
        result["answer"]   = answer
        results.append(result)

    scores        = [r["similarity_score"] for r in results]
    average_score = round(sum(scores) / len(scores), 1) if scores else 0

    return {
        "individual_results"       : results,
        "average_similarity_score" : average_score
    }