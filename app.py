# app.py — PrepAI Interview System
# Fixed: finish_interview now has @app.route decorator
# Fixed: parallel processing for video + audio + report generation
# Fixed: violations tracking

from flask import Flask, render_template, request, jsonify
from concurrent.futures import ThreadPoolExecutor
import os, sys, time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.llm_engine    import generate_questions, evaluate_answer, generate_final_report
from modules.speech_engine import (
    record_and_transcribe,
    listen_for_yes_no,
    start_continuous_recording,
    stop_continuous_recording
)
from modules.video_engine  import run_video_in_background, stop_video_analysis
from modules.bert_engine   import get_similarity_score
from config import INTERVIEW_TYPES, MAX_QUESTIONS

app = Flask(__name__)
app.secret_key = "prepai_secret_key_2025"

interview_data = {
    "questions"        : [],
    "answers"          : [],
    "evaluations"      : [],
    "current_question" : 0,
    "interview_type"   : "",
    "video_thread"     : None,
    "is_active"        : False,
    "audio_stats"      : {},
    "violations"       : {},
    "report"           : {}
}


# ── HOME ──────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


# ── START INTERVIEW ───────────────────────────────────
@app.route("/start_interview", methods=["POST"])
def start_interview():
    global interview_data
    interview_type = request.json.get("interview_type")
    print(f"\n🎯 Starting {interview_type} interview")

    questions = generate_questions(interview_type)

    interview_data = {
        "questions"        : questions,
        "answers"          : [],
        "evaluations"      : [],
        "current_question" : 0,
        "interview_type"   : interview_type,
        "video_thread"     : None,
        "is_active"        : True,
        "audio_stats"      : {},
        "violations"       : {},
        "report"           : {}
    }

    interview_data["video_thread"] = run_video_in_background()
    start_continuous_recording()

    return jsonify({
        "success"         : True,
        "total_questions" : len(questions),
        "first_question"  : questions[0]
    })


# ── GET QUESTION ──────────────────────────────────────
@app.route("/get_question", methods=["GET"])
def get_question():
    current   = interview_data["current_question"]
    questions = interview_data["questions"]
    if current >= len(questions):
        return jsonify({"finished": True})
    return jsonify({
        "finished"        : False,
        "question"        : questions[current],
        "question_number" : current + 1,
        "total_questions" : len(questions)
    })


# ── RECORD ANSWER ─────────────────────────────────────
@app.route("/record_answer", methods=["POST"])
def record_answer():
    global interview_data
    current        = interview_data["current_question"]
    question       = interview_data["questions"][current]
    interview_type = interview_data["interview_type"]

    # Handle skip
    body = request.get_json(silent=True) or {}
    if body.get("skip"):
        return _save_skip(current, question)

    print(f"\n🎤 Recording answer for Q{current+1}...")
    answer_text = record_and_transcribe(duration=15)

    if not answer_text:
        print("⚠️ No speech detected")
        return jsonify({
            "success"    : True,
            "user_spoke" : False,
            "message"    : "silent"
        })

    return _evaluate_and_respond(current, question, answer_text, interview_type)


# ── CHECK IF USER KNOWS (after silence) ───────────────
@app.route("/check_knows", methods=["POST"])
def check_knows():
    global interview_data
    current        = interview_data["current_question"]
    question       = interview_data["questions"][current]
    interview_type = interview_data["interview_type"]

    print("👂 Listening for yes/no...")
    response = listen_for_yes_no(duration=6)
    print(f"🗣️ User said: {response}")

    if response == "yes":
        answer_text = record_and_transcribe(duration=20)
        if not answer_text:
            return _save_skip(current, question)
        return _evaluate_and_respond(current, question, answer_text, interview_type)
    else:
        return _save_skip(current, question)


# ── LOG VIOLATION ─────────────────────────────────────
@app.route("/log_violation", methods=["POST"])
def log_violation():
    global interview_data
    data = request.get_json(silent=True) or {}
    interview_data["violations"] = {
        "tab_switches"     : data.get("tab_switches", 0),
        "total_violations" : data.get("total_violations", 0)
    }
    print(f"⚠️ Violations: {interview_data['violations']}")
    return jsonify({"success": True})


# ── FINISH INTERVIEW ──────────────────────────────────
# BUG FIX: This was missing @app.route in original code!
@app.route("/finish_interview", methods=["POST"])
def finish_interview():
    global interview_data
    t0             = time.time()
    evaluations    = interview_data["evaluations"]
    interview_type = interview_data["interview_type"]

    # Run all 3 heavy operations IN PARALLEL — reduces wait from ~20s to ~6s
    with ThreadPoolExecutor(max_workers=3) as executor:
        f_video  = executor.submit(stop_video_analysis)
        f_audio  = executor.submit(stop_continuous_recording)
        f_report = executor.submit(generate_final_report, interview_type, evaluations)

        # Each gets a timeout — never hangs forever
        try:
            video_scores = f_video.result(timeout=12)
        except Exception:
            print("⚠️ Video timeout — using fallback")
            video_scores = {
                "eye_contact_score" : 5,
                "confidence_score"  : 5,
                "expression_score"  : 5,
                "head_pose_score"   : 5
            }

        try:
            audio_path, audio_stats = f_audio.result(timeout=8)
        except Exception:
            print("⚠️ Audio timeout — using fallback")
            audio_path, audio_stats = None, {}

        try:
            final_report = f_report.result(timeout=15)
        except Exception:
            print("⚠️ Report timeout — using fallback")
            final_report = {
                "overall_summary" : "Interview completed. Keep practising!",
                "top_strengths"   : ["Completed all questions", "Showed effort"],
                "weak_spots"      : ["Needs more practice", "Review core concepts"],
                "study_plan"      : ["Study daily", "Practice mock interviews", "Review fundamentals", "Work on communication", "Build projects"],
                "encouragement"   : "Every session makes you better!"
            }

    interview_data["audio_stats"] = audio_stats

    answer_scores    = [e["combined_score"] for e in evaluations]
    avg_answer_score = round(sum(answer_scores) / len(answer_scores), 1) if answer_scores else 0
    audio_confidence = audio_stats.get("audio_confidence_score", video_scores.get("confidence_score", 5))

    overall_score = round(
        (avg_answer_score                         * 0.60) +
        (video_scores.get("confidence_score", 5)  * 0.25) +
        (audio_confidence                         * 0.15), 1
    )

    report_data = {
        "interview_type"   : interview_type,
        "overall_score"    : overall_score,
        "avg_answer_score" : avg_answer_score,
        "video_scores"     : video_scores,
        "audio_stats"      : audio_stats,
        "evaluations"      : evaluations,
        "final_report"     : final_report
    }

    interview_data["report"]    = report_data
    interview_data["is_active"] = False
    print(f"\n✅ Done in {time.time()-t0:.1f}s — Score: {overall_score}/10")
    return jsonify({"success": True, "report": report_data})


# ── HELPERS ───────────────────────────────────────────

def _evaluate_and_respond(current, question, answer_text, interview_type):
    llm_eval    = evaluate_answer(question, answer_text, interview_type)
    bert_result = get_similarity_score(answer_text, interview_type, question)

    combined_score = round(
        (llm_eval["score"] * 0.6) + (bert_result["similarity_score"] * 0.4), 1
    )

    evaluation = {
        "question"        : question,
        "answer"          : answer_text,
        "llm_score"       : llm_eval["score"],
        "bert_score"      : bert_result["similarity_score"],
        "combined_score"  : combined_score,
        "feedback"        : llm_eval["feedback"],
        "improvement"     : llm_eval["improvement"],
        "keywords_missed" : llm_eval.get("keywords_missed", [])
    }

    interview_data["answers"].append(answer_text)
    interview_data["evaluations"].append(evaluation)
    interview_data["current_question"] += 1

    if combined_score >= 7:
        ai_reaction = f"Great answer! {llm_eval['feedback']} Let's move on."
    elif combined_score >= 5:
        ai_reaction = f"Good attempt. {llm_eval['feedback']} Let's continue."
    else:
        ai_reaction = f"Thanks for trying. {llm_eval['feedback']} Let's keep going."

    return jsonify({
        "success"         : True,
        "user_spoke"      : True,
        "answer"          : answer_text,
        "score"           : combined_score,
        "feedback"        : llm_eval["feedback"],
        "improvement"     : llm_eval["improvement"],
        "ai_reaction"     : ai_reaction,
        "question_number" : current + 1,
        "is_last"         : interview_data["current_question"] >= len(interview_data["questions"])
    })


def _save_skip(current, question):
    evaluation = {
        "question"        : question,
        "answer"          : "",
        "llm_score"       : 0,
        "bert_score"      : 0,
        "combined_score"  : 0,
        "feedback"        : "Question was skipped",
        "improvement"     : "Study this topic and try to answer next time",
        "keywords_missed" : []
    }
    interview_data["answers"].append("")
    interview_data["evaluations"].append(evaluation)
    interview_data["current_question"] += 1

    return jsonify({
        "success"         : True,
        "user_spoke"      : False,
        "answer"          : "",
        "score"           : 0,
        "feedback"        : "Skipped",
        "ai_reaction"     : "No problem! Let's move to the next question.",
        "question_number" : current + 1,
        "is_last"         : interview_dataecho *.wav>>.gitignore["current_question"] >= len(interview_data["questions"])
    })



if __name__ == "__main__":
    app.run(debug=True, port=5000)