# modules/llm_engine.py
# Fixed:
#   - Self-introduction always as Q1
#   - JSON cleanup (strips markdown code blocks before parsing)
#   - Smaller prompts = faster responses
#   - Sends only scores to final report (not full answers) = much faster
#   - Fallback questions for DevOps field

import json
import re
import os
from groq import Groq
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GROQ_API_KEY, MODEL_NAME, MAX_QUESTIONS

client = Groq(api_key=GROQ_API_KEY)


# ── JSON HELPER ───────────────────────────────────────────────────────────
def _parse_json(text: str):
    """Safely parse JSON from LLM — strips markdown fences first."""
    # Remove ```json ... ``` or ``` ... ```
    text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object/array inside the text
        for pattern in [r'\{[\s\S]*\}', r'\[[\s\S]*\]']:
            match = re.search(pattern, text)
            if match:
                try:
                    return json.loads(match.group())
                except Exception:
                    pass
    return None


# ── GENERATE QUESTIONS ────────────────────────────────────────────────────
def generate_questions(interview_type):
    """
    Generate 5 questions:
    Q1 = Self Introduction (always)
    Q2-Q5 = Field-specific questions from Groq
    """
    self_intro = "Please introduce yourself — tell me about your background, your skills, and why you are interested in this role."

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional interviewer. "
                        "Generate exactly 4 interview questions for the given job role. "
                        "Mix 2 conceptual and 2 situational questions. "
                        "No yes/no questions. "
                        'Return ONLY a JSON array: ["q1","q2","q3","q4"]'
                    )
                },
                {
                    "role": "user",
                    "content": f"Generate 4 interview questions for: {interview_type}"
                }
            ],
            max_tokens=400,
            temperature=0.7
        )

        content = response.choices[0].message.content.strip()
        questions = _parse_json(content)

        if isinstance(questions, list) and len(questions) >= 4:
            print(f"✅ Generated {len(questions)} questions for {interview_type}")
            return [self_intro] + questions[:4]

    except Exception as e:
        print(f"⚠️ Groq question generation failed: {e}")

    print("📂 Using backup questions")
    return load_backup_questions(interview_type)


# ── EVALUATE ANSWER ───────────────────────────────────────────────────────
def evaluate_answer(question, answer, interview_type):
    """
    Evaluate a single answer.
    Returns score/10, feedback, improvement, keywords_missed.
    """
    if not answer or len(answer.strip()) < 5:
        return {
            "score"          : 0,
            "feedback"       : "No answer was provided.",
            "improvement"    : "Practice speaking your answer clearly and confidently.",
            "keywords_missed": []
        }

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are an expert {interview_type} interviewer. "
                        "Evaluate the answer and return ONLY valid JSON, no markdown:\n"
                        '{"score":<0-10>,"feedback":"<1 sentence what was good>",'
                        '"improvement":"<1 specific actionable tip>","keywords_missed":["<kw1>","<kw2>"]}'
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n"
                        f"Answer: {answer}\n"
                        "Evaluate this answer."
                    )
                }
            ],
            max_tokens=300,
            temperature=0.3
        )

        content = response.choices[0].message.content.strip()
        result  = _parse_json(content)

        if isinstance(result, dict) and "score" in result:
            result["score"] = max(0, min(10, int(result.get("score", 5))))
            return result

    except Exception as e:
        print(f"⚠️ Evaluation error: {e}")

    return {
        "score"          : 5,
        "feedback"       : "Answer received and noted.",
        "improvement"    : f"Try to include more specific examples related to {interview_type}.",
        "keywords_missed": []
    }


# ── GENERATE FINAL REPORT ─────────────────────────────────────────────────
def generate_final_report(interview_type, all_evaluations):
    """
    Generate final performance report.
    Sends only Q + score (NOT full answers) to keep prompt small and fast.
    """
    if not all_evaluations:
        return _default_report()

    # Build compact summary — only question title + score (not full answers)
    summary = "\n".join([
        f"Q{i+1}: {ev['question'][:80]} | Score:{ev['combined_score']}/10 | {ev.get('feedback','')[:60]}"
        for i, ev in enumerate(all_evaluations)
    ])
    avg = round(sum(e["combined_score"] for e in all_evaluations) / len(all_evaluations), 1)

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert career coach. "
                        "Analyse this mock interview and return ONLY valid JSON, no markdown:\n"
                        '{"overall_summary":"<2 sentences>","top_strengths":["<s1>","<s2>","<s3>"],'
                        '"weak_spots":["<w1>","<w2>","<w3>"],'
                        '"study_plan":["<t1>","<t2>","<t3>","<t4>","<t5>"],'
                        '"encouragement":"<1 motivating sentence>"}'
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Role: {interview_type} | Avg Score: {avg}/10\n"
                        f"Questions & Scores:\n{summary}"
                    )
                }
            ],
            max_tokens=600,
            temperature=0.5
        )

        content = response.choices[0].message.content.strip()
        report  = _parse_json(content)

        if isinstance(report, dict) and "overall_summary" in report:
            return report

    except Exception as e:
        print(f"⚠️ Report generation error: {e}")

    return _default_report()


# ── HELPERS ───────────────────────────────────────────────────────────────
def _default_report():
    return {
        "overall_summary" : "Interview completed. Keep practising to improve your scores.",
        "top_strengths"   : ["Completed the interview", "Attempted all questions", "Showed effort"],
        "weak_spots"      : ["Need more practice", "Expand technical knowledge", "Work on answer structure"],
        "study_plan"      : [
            "Review core concepts for your field daily",
            "Practice answering with the STAR method",
            "Do mock interviews every week",
            "Record yourself and watch it back",
            "Read industry blogs and stay updated"
        ],
        "encouragement" : "Every practice session makes you better — keep going!"
    }


def load_backup_questions(interview_type):
    """Load backup questions from JSON files or hardcoded fallback."""
    self_intro = "Please introduce yourself — tell me about your background, your skills, and why you are interested in this role."

    type_map = {
        "Software Engineer" : "software_engineer",
        "Data Analyst"      : "data_analyst",
        "HR / Behavioral"   : "hr_behavioral",
        "DevOps Engineer"   : "software_engineer",  # reuse SE questions as fallback
    }

    filename = type_map.get(interview_type, "software_engineer")
    filepath = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "question_bank",
        f"{filename}.json"
    )

    try:
        with open(filepath, "r") as f:
            qs = json.load(f)
        return [self_intro] + qs[:4]
    except Exception:
        # Hardcoded fallback — never crashes
        fallbacks = {
            "Software Engineer": [
                "Explain the difference between an array and a linked list and when you would use each.",
                "Describe a challenging bug you fixed and how you approached solving it.",
                "What is object-oriented programming? Explain its four core principles.",
                "How would you design a URL shortening service like bit.ly?"
            ],
            "Data Analyst": [
                "Explain the difference between INNER JOIN and LEFT JOIN in SQL with an example.",
                "How would you handle missing data in a dataset before analysis?",
                "Describe a project where you used data to influence a business decision.",
                "What is the difference between correlation and causation? Give an example."
            ],
            "HR / Behavioral": [
                "Tell me about a time you had a conflict with a team member. How did you resolve it?",
                "Describe a situation where you had to manage multiple deadlines. What did you do?",
                "Give an example of a time you showed leadership without having a formal authority.",
                "Tell me about your biggest professional failure and what you learned from it."
            ],
            "DevOps Engineer": [
                "Explain the difference between Docker containers and virtual machines.",
                "How would you set up a CI/CD pipeline for a microservices application?",
                "What is Kubernetes and what problems does it solve?",
                "How do you monitor application performance in production? What tools do you use?"
            ]
        }
        qs = fallbacks.get(interview_type, fallbacks["Software Engineer"])
        return [self_intro] + qs[:4]