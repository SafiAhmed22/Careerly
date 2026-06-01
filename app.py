from flask import Flask, request, jsonify, redirect, send_file
from flask_cors import CORS
from openai import OpenAI
import os
import json
import tempfile
from werkzeug.utils import secure_filename
import traceback
import random
from dotenv import load_dotenv

# Import the CareerAutomationSystem
from main import CareerAutomationSystem
from phase3 import VoiceProcessor
import auth

#create env file to store api keys
load_dotenv()

app = Flask(__name__)
CORS(app)

# Configuration — use temp dir for uploads/outputs so Flask debug reloader doesn't restart on every upload
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = os.path.join(tempfile.gettempdir(), 'careerly_uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(tempfile.gettempdir(), 'careerly_outputs')

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Read OpenAI API key from environment (configured via .env)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

# Initialize the career automation system / voice processor
career_system = None
voice_processor = None

def get_career_system():
    """Get or create career automation system instance"""
    global career_system
    if career_system is None:
        career_system = CareerAutomationSystem(OPENAI_API_KEY)
    return career_system


def get_voice_processor():
    """Get or create global VoiceProcessor (phase3) instance"""
    global voice_processor
    if voice_processor is None:
        # VoiceProcessor loads Whisper model in __init__
        voice_processor = VoiceProcessor()
    return voice_processor

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'pdf', 'doc', 'docx'}


# ----- Auth: ensure DB exists on startup -----
auth.init_db()


@app.route('/')
def index():
    """Redirect to login — entry is only through login or signup."""
    return redirect('/login')


@app.route('/login')
def serve_login():
    """Serve the login page."""
    with open('login (2).html', 'r', encoding='utf-8') as f:
        return f.read()


@app.route('/signup')
def serve_signup():
    """Serve the signup page."""
    with open('signup.html', 'r', encoding='utf-8') as f:
        return f.read()

#Contains both modules
@app.route('/home')
def serve_home():
    """Serve the main landing (index 3) after login — CV vs Mock Interview."""
    with open('index (3).html', 'r', encoding='utf-8') as f:
        return f.read()


@app.route('/careerly-app.html')
def serve_careerly_app():
    """Serve the CV app (from link on home page)."""
    with open('careerly-app.html', 'r', encoding='utf-8') as f:
        return f.read()


@app.route('/mock-interview.html')
def serve_mock_interview():
    """Serve mock interview page (from link on home page)."""
    with open('mock-interview.html', 'r', encoding='utf-8') as f:
        return f.read()


@app.route('/api/login', methods=['POST'])
def login():
    """Verify username and password against users.db. Returns success + user or error."""
    try:
        data = request.get_json(force=True, silent=True) or {}
        username = (data.get('username') or '').strip()
        password = data.get('password') or ''

        if not username or not password:
            return jsonify({'success': False, 'error': 'Username and password are required.'}), 400

        result = auth.authenticate_user(username, password)
        if not result['success']:
            return jsonify({'success': False, 'error': result['error']}), 401
        return jsonify({'success': True, 'user': result['user']})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': 'Login failed.'}), 500


@app.route('/api/signup', methods=['POST'])
def signup():
    """Register a new user. Expects first_name, last_name, username, email, password."""
    try:
        data = request.get_json(force=True, silent=True) or {}
        first_name = (data.get('first_name') or '').strip()
        last_name = (data.get('last_name') or '').strip()
        username = (data.get('username') or '').strip()
        email = (data.get('email') or '').strip()
        password = data.get('password') or ''

        if not first_name or not last_name or not username or not email or not password:
            return jsonify({'success': False, 'error': 'All fields are required.'}), 400
        if len(password) < 8:
            return jsonify({'success': False, 'error': 'Password must be at least 8 characters.'}), 400
        if '@' not in email or '.' not in email:
            return jsonify({'success': False, 'error': 'Please enter a valid email address.'}), 400

        result = auth.create_user(first_name, last_name, username, email, password)
        if not result['success']:
            return jsonify({'success': False, 'error': result['error']}), 400
        return jsonify({'success': True, 'user_id': result['user_id'], 'message': 'Account created successfully.'})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': 'Signup failed.'}), 500


# ============== TEXT INTERVIEW (phase2 logic) ==============

def _normalize_experience(level):
    """Map frontend 'Mid-Level' to phase2 'Mid' for prompt dicts."""
    if level == "Mid-Level":
        return "Mid"
    return level or "Junior"

def _text_interview_generate_questions(openai_client, job_position, experience_level, difficulty):
    """Phase2: Generate 5 interview questions. Returns list of question strings."""
    exp = _normalize_experience(experience_level)
    exp_level_descriptions = {
        "Beginner": "Has theoretical knowledge but limited practical experience. Focus on fundamentals and basic concepts.",
        "Junior": "Has 1-2 years of experience. Can handle implementation tasks with guidance. Mix of fundamentals and practical scenarios.",
        "Mid": "Has 3-5 years of experience. Works independently. Focus on system design, trade-offs, and real-world scenarios.",
        "Senior": "Has 5+ years of experience. Leads projects and mentors others. Focus on architecture, scaling, and complex problem-solving.",
    }
    difficulty_guidelines = {
        "Easy": "Questions should test basic understanding. No complex scenarios. Focus on definitions and simple use cases.",
        "Medium": "Questions should test practical knowledge. Include scenario-based questions. Expect some depth in answers.",
        "Hard": "Questions should test deep expertise. Include system design, trade-off analysis, and complex problem-solving.",
    }
    mix_matrix = [
        ("Beginner", "Easy", "5 fundamental/conceptual questions"),
        ("Beginner", "Medium", "4 fundamental + 1 practical scenario question"),
        ("Beginner", "Hard", "3 fundamental + 2 practical scenario questions"),
        ("Junior", "Easy", "4 fundamental + 1 practical scenario question"),
        ("Junior", "Medium", "3 fundamental + 2 practical scenario questions"),
        ("Junior", "Hard", "2 fundamental + 3 practical scenario questions"),
        ("Mid", "Easy", "3 fundamental + 2 practical scenario questions"),
        ("Mid", "Medium", "2 fundamental + 3 practical scenario questions"),
        ("Mid", "Hard", "1 fundamental + 2 system design + 2 complex scenario questions"),
        ("Senior", "Easy", "2 fundamental + 3 practical scenario questions"),
        ("Senior", "Medium", "1 fundamental + 2 system design + 2 complex scenario questions"),
        ("Senior", "Hard", "1 fundamental + 2 system design + 2 architecture/scalability questions"),
    ]
    mix_map = {(e, d): m for e, d, m in mix_matrix}
    question_type_guidelines = {
        "Beginner": "Use questions starting with: 'What is...?', 'Explain the concept of...', 'What's the difference between X and Y?'",
        "Junior": "Use questions like: 'How would you implement...?', 'Describe a situation where you used...', 'What approach would you take to...?'",
        "Mid": "Use questions like: 'Design a solution for...', 'Compare X and Y for...', 'How would you optimize...', 'What are the trade-offs between...?'",
        "Senior": "Use questions like: 'Architect a system that...', 'What are the trade-offs between...', 'How would you scale...', 'Design a distributed...'",
    }
    exp_desc = exp_level_descriptions.get(exp, "Adjust questions appropriately based on this experience level.")
    difficulty_desc = difficulty_guidelines.get(difficulty, "Balance questions appropriately for this difficulty level.")
    mix_guideline = mix_map.get((exp, difficulty), "Mix of fundamental, practical, and design questions appropriate for this combination.")
    question_type = question_type_guidelines.get(exp, "Use appropriate technical questions for this role.")
    prompt = f"""
You are an expert technical interviewer conducting a {difficulty} difficulty interview for a {exp} level {job_position}.

CANDIDATE PROFILE:
- Job Position: {job_position}
- Experience Level: {exp}
- Interview Difficulty: {difficulty}

EXPERIENCE LEVEL GUIDELINE:
{exp_desc}

DIFFICULTY LEVEL GUIDELINE:
{difficulty_desc}

QUESTION MIX REQUIREMENT:
Generate {mix_guideline}

QUESTION STYLE GUIDELINE:
{question_type}

TASK:
Generate 5 highly relevant technical interview questions that PERFECTLY MATCH:
1. The job position ({job_position})
2. The experience level ({exp})
3. The difficulty level ({difficulty})

IMPORTANT RULES:
- Questions must be SPECIFIC to {job_position} role (not generic questions that could apply to any role)
- Adjust complexity based on {exp} level
- Match depth to {difficulty} difficulty
- Questions should progressively increase in difficulty (start easier, get harder)
- Include a mix of theory and practical application
- For Senior level, include questions about trade-offs, scalability, and architecture
- For Hard difficulty, include questions that require deep expertise and problem-solving

VARIETY REQUIREMENT:
- Do NOT repeat questions from previous interviews — generate fresh, unique questions every time
- Explore different sub-topics, edge cases, and angles within {job_position}
- Avoid starting multiple questions with the same opening phrase
- Random seed for this session: {random.randint(1000, 9999)}

Return JSON ONLY in this format:

{{
 "questions":[
   "Question 1",
   "Question 2",
   "Question 3",
   "Question 4",
   "Question 5"
 ]
}}
"""
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.9,
        top_p=0.95,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "You are an expert technical interviewer. Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return data.get("questions", [])[:5]


def _text_interview_generate_report(openai_client, job_position, experience_level, difficulty, qa_data):
    """Phase2: Generate evaluation report from Q&A. Returns report string."""
    qa_text = json.dumps(qa_data, indent=2)
    prompt = f"""
You are a senior technical interviewer evaluating a candidate. You must be honest and strict in your scoring.

Candidate:
Job Position: {job_position}
Experience Level: {experience_level}
Interview Difficulty: {difficulty}

Interview Data:
{qa_text}

STRICT SCORING RULES — READ THESE FIRST BEFORE EVALUATING:

1. SKIPPED QUESTIONS: If the candidate left an answer blank or typed nothing, that question scores 0/10 across all criteria. Do not give any partial credit for skipped questions.

2. NONSENSE / GIBBERISH ANSWERS: If the candidate typed random characters (e.g. "sdsdsds", "asdfgh", "xxx", "123"), that answer scores 0/10 across all criteria. Do not give grammar credit just because gibberish has no grammatical errors — it is not a real answer.

3. IRRELEVANT ANSWERS: If the candidate typed something that has nothing to do with the question, score it 1/10 maximum for all criteria.

4. DO NOT INFLATE SCORES: If most questions were skipped or answered with nonsense, the Final Score must reflect that honestly. A candidate who skips 4 out of 5 questions cannot score above 2/10 overall.

5. GRAMMAR RULE: Grammar should only be scored if a real, meaningful answer was given. Gibberish and blank answers get 0/10 for grammar — not 5/10 just because there are no grammatical errors.

6. BEGINNER/EASY LENIENCY: Only be less strict for beginner level or easy difficulty IF the candidate genuinely attempted the questions with real answers. Leniency does not apply to skipped or gibberish answers.

Evaluation Criteria:

1. Technical Knowledge
2. Grammar
3. Clarity
4. Confidence
5. Relevance

Generate a detailed report including:

- Technical Knowledge Review
- Grammar Review
- Clarity Assessment
- Confidence Assessment
- Relevance of Answers
- Suggestions for Improvement
- Final Score out of 10
"""
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {"role": "system", "content": "You are a strict but fair senior technical interviewer. Never inflate scores. Skipped and gibberish answers must score 0."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


@app.route('/api/interview/text/generate-questions', methods=['POST'])
def interview_text_generate_questions():
    """Generate 5 interview questions for text interview (phase2 logic)."""
    try:
        data = request.get_json(force=True, silent=True) or {}
        job_position = (data.get('job_position') or '').strip()
        experience_level = (data.get('experience_level') or '').strip()
        difficulty = (data.get('difficulty') or '').strip()
        if not job_position or not experience_level or not difficulty:
            return jsonify({'success': False, 'error': 'job_position, experience_level, and difficulty are required.'}), 400
        client = OpenAI(api_key=OPENAI_API_KEY)
        questions = _text_interview_generate_questions(client, job_position, experience_level, difficulty)
        if not questions or len(questions) < 5:
            return jsonify({'success': False, 'error': 'Failed to generate 5 questions.'}), 500
        return jsonify({'success': True, 'questions': questions})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/interview/text/submit', methods=['POST'])
def interview_text_submit():
    """Submit text interview Q&A and get AI evaluation report (phase2 logic)."""
    try:
        data = request.get_json(force=True, silent=True) or {}
        job_position = (data.get('job_position') or '').strip()
        experience_level = (data.get('experience_level') or '').strip()
        difficulty = (data.get('difficulty') or '').strip()
        qa = data.get('questions_and_answers') or []
        if not job_position or not experience_level or not difficulty:
            return jsonify({'success': False, 'error': 'job_position, experience_level, and difficulty are required.'}), 400
        if not qa or len(qa) < 1:
            return jsonify({'success': False, 'error': 'questions_and_answers is required.'}), 400
        client = OpenAI(api_key=OPENAI_API_KEY)
        report = _text_interview_generate_report(client, job_position, experience_level, difficulty, qa)
        return jsonify({'success': True, 'report': report})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


def _voice_interview_generate_report(openai_client, job_position, experience_level, difficulty, qa_data):
    """
    Phase3-style voice interview report.
    qa_data is a list of {question, transcript, voice_analysis}.
    """
    # Build condensed metrics summary per question, mirroring phase3.py
    all_metrics = []
    for item in qa_data:
        item = item or {}
        metrics = item.get("voice_analysis") or {}
        all_metrics.append({
            "question": (item.get("question") or "")[:50] + "...",
            "tone": metrics.get("tone"),
            "pitch": metrics.get("pitch"),
            "speech_pace": metrics.get("speech_pace"),
            "words_per_minute": metrics.get("words_per_minute"),
            "filler_words": metrics.get("filler_words"),
            "filler_assessment": metrics.get("filler_assessment"),
            "speech_clarity": metrics.get("speech_clarity"),
            "confidence": metrics.get("confidence"),
            "confidence_score": metrics.get("confidence_score"),
            "background_noise": metrics.get("background_noise"),
            "pause_count": metrics.get("pause_count"),
            "pause_assessment": metrics.get("pause_assessment"),
        })

    qa_text = json.dumps(qa_data, indent=2)
    metrics_summary = json.dumps(all_metrics, indent=2)

    prompt = f"""
You are evaluating a voice interview. Below is the interview data AND detailed voice analysis metrics. You must be honest and strict in your scoring.

==========================================
INTERVIEW DETAILS
==========================================
Job Position: {job_position}
Experience Level: {experience_level}
Difficulty: {difficulty}

==========================================
VOICE METRICS SUMMARY (PER QUESTION)
==========================================
{metrics_summary}

==========================================
FULL INTERVIEW DATA
==========================================
{qa_text}

==========================================
STRICT SCORING RULES — READ THESE FIRST
==========================================

1. EMPTY / SILENT ANSWERS: If the transcript is blank, empty, or just silence, that question scores 0/10 across all content criteria (Relevance, Technical Correctness, Clarity, Grammar). Do not award partial credit.

2. NONSENSE / GIBBERISH TRANSCRIPTS: If the transcript contains only random sounds, filler noise, or incoherent words with no meaningful content, score 0/10 for all content criteria.

3. IRRELEVANT ANSWERS: If the candidate spoke but the content has nothing to do with the question, score 1/10 maximum for content criteria.

4. DO NOT INFLATE SCORES: If most answers were empty or nonsensical, the Overall Score must reflect that honestly. A candidate who answered 1 out of 5 questions cannot score above 2/10 overall.

5. VOICE METRICS EDGE CASE: If eye_contact_pct, confidence_score, or words_per_minute are 0 or extremely low, this may indicate a technical/detection issue. Do not penalise heavily for metrics alone unless the transcript also confirms poor performance.

6. BEGINNER/EASY LENIENCY: Only apply leniency if the candidate genuinely attempted the questions with real spoken answers. Leniency never applies to silent or gibberish responses.

==========================================
EVALUATION REQUIREMENTS
==========================================

Based on the voice metrics above, evaluate:

SPEECH CONTENT (use transcript)
1. Answer Relevance (0-10) - Does it answer the question?
2. Technical Correctness (0-10) - Is the information accurate?
3. Explanation Clarity (0-10) - Is it well structured?

SPEECH QUALITY (use voice metrics)
4. Speech Clarity (0-10) - Based on the "speech_clarity" field
5. Grammar (0-10) - From transcript
6. Filler Word Usage (0-10) - Based on "filler_words" count and "filler_assessment"

VOICE CHARACTERISTICS (use voice metrics)
7. Confidence (0-10) - Based on "confidence_score" field
8. Speech Pace (0-10) - Based on "words_per_minute" and "speech_pace" field

ADDITIONAL INSIGHTS (use voice metrics)
9. Tone Assessment - Based on "tone" field
10. Pause Analysis - Based on "pause_count" and "pause_assessment"
11. Background Noise Impact - Based on "background_noise" field

==========================================
OUTPUT FORMAT
==========================================

Generate a detailed report with:

1. EXECUTIVE SUMMARY
   - Overall Score (average of all 8 scores above)
   - Key Strength
   - Key Area to Improve

2. QUESTION-BY-QUESTION BREAKDOWN
   For each question, show:
   - Question
   - Content Scores (Relevance, Technical, Clarity)
   - Voice Metrics (Tone, Pitch, Pace, Clarity, Confidence)
   - Key Feedback

3. VOICE ANALYSIS SUMMARY
   - Average Confidence Score
   - Average Filler Words per Answer
   - Average Speech Pace
   - Tone Consistency
   - Pause Pattern Assessment

4. RECOMMENDATIONS
   - Based on filler words, pace, pauses, and content gaps

Be specific and reference the actual metrics provided.
"""
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {"role": "system", "content": "You are a strict but fair senior technical interviewer. Never inflate scores. Empty or gibberish answers must score 0."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


@app.route('/api/interview/voice/generate-questions', methods=['POST'])
def interview_voice_generate_questions():
    """Generate 5 interview questions for voice interview (same logic as text/phase3)."""
    try:
        data = request.get_json(force=True, silent=True) or {}
        job_position = (data.get('job_position') or '').strip()
        experience_level = (data.get('experience_level') or '').strip()
        difficulty = (data.get('difficulty') or '').strip()
        if not job_position or not experience_level or not difficulty:
            return jsonify({'success': False, 'error': 'job_position, experience_level, and difficulty are required.'}), 400
        client = OpenAI(api_key=OPENAI_API_KEY)
        questions = _text_interview_generate_questions(client, job_position, experience_level, difficulty)
        if not questions or len(questions) < 5:
            return jsonify({'success': False, 'error': 'Failed to generate 5 questions.'}), 500
        return jsonify({'success': True, 'questions': questions})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/interview/voice/analyze-answer', methods=['POST'])
def interview_voice_analyze_answer():
    """
    Accept an audio answer for a single question, run phase3 VoiceProcessor
    transcription + voice analysis, and return transcript + metrics.
    Expects multipart/form-data with fields:
      - audio (file)
      - question (text)
    Optional (for context only): job_position, experience_level, difficulty.
    """
    try:
        if 'audio' not in request.files:
            return jsonify({'success': False, 'error': 'audio file is required.'}), 400
        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({'success': False, 'error': 'audio file is required.'}), 400

        # Save WAV file from frontend directly (frontend will send audio/wav)
        safe_name = secure_filename(audio_file.filename or 'answer.wav')
        wav_path = os.path.join(app.config['UPLOAD_FOLDER'], f"voice_{safe_name}")
        audio_file.save(wav_path)

        vp = get_voice_processor()
        transcript = vp.transcribe(wav_path)
        voice_metrics = vp.analyze_voice(wav_path, transcript)

        return jsonify({
            'success': True,
            'transcript': transcript,
            'voice_analysis': voice_metrics,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/interview/voice/submit', methods=['POST'])
def interview_voice_submit():
    """
    Submit all voice interview Q&A (with voice_analysis) and get AI evaluation report.
    Body JSON:
      - job_position
      - experience_level
      - difficulty
      - questions_and_answers: [{question, transcript, voice_analysis}, ...]
    """
    try:
        data = request.get_json(force=True, silent=True) or {}
        job_position = (data.get('job_position') or '').strip()
        experience_level = (data.get('experience_level') or '').strip()
        difficulty = (data.get('difficulty') or '').strip()
        qa = data.get('questions_and_answers') or []
        if not job_position or not experience_level or not difficulty:
            return jsonify({'success': False, 'error': 'job_position, experience_level, and difficulty are required.'}), 400
        if not qa or len(qa) < 1:
            return jsonify({'success': False, 'error': 'questions_and_answers is required.'}), 400
        client = OpenAI(api_key=OPENAI_API_KEY)
        report = _voice_interview_generate_report(client, job_position, experience_level, difficulty, qa)
        return jsonify({'success': True, 'report': report})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


def _webcam_interview_generate_questions(openai_client, job_position, experience_level, difficulty):
    """Phase4-style webcam question generation."""
    exp_descriptions = {
        "Beginner": "Theoretical knowledge, limited practical experience. Focus on fundamentals.",
        "Junior":   "1–2 years experience. Mix of fundamentals and practical scenarios.",
        "Mid":      "3–5 years experience. System design, trade-offs, real-world scenarios.",
        "Senior":   "5+ years experience. Architecture, scaling, complex problem-solving.",
    }
    diff_guidelines = {
        "Easy":   "Basic understanding. Definitions and simple use cases.",
        "Medium": "Practical knowledge. Scenario-based questions with some depth.",
        "Hard":   "Deep expertise. System design, trade-off analysis, complex problems.",
    }
    mix_matrix = {
        ("Beginner","Easy"):   "5 fundamental/conceptual questions",
        ("Beginner","Medium"): "4 fundamental + 1 practical scenario",
        ("Beginner","Hard"):   "3 fundamental + 2 practical scenario questions",
        ("Junior",  "Easy"):   "4 fundamental + 1 practical scenario",
        ("Junior",  "Medium"): "3 fundamental + 2 practical scenario questions",
        ("Junior",  "Hard"):   "2 fundamental + 3 practical scenario questions",
        ("Mid",     "Easy"):   "3 fundamental + 2 practical scenario questions",
        ("Mid",     "Medium"): "2 fundamental + 3 practical scenario questions",
        ("Mid",     "Hard"):   "1 fundamental + 2 system design + 2 complex scenario questions",
        ("Senior",  "Easy"):   "2 fundamental + 3 practical scenario questions",
        ("Senior",  "Medium"): "1 fundamental + 2 system design + 2 complex scenario questions",
        ("Senior",  "Hard"):   "1 fundamental + 2 system design + 2 architecture/scalability questions",
    }
    question_style = {
        "Beginner": "Use 'What is...?', 'Explain the concept of...', 'Difference between X and Y?'",
        "Junior":   "Use 'How would you implement...?', 'Describe a situation where...?'",
        "Mid":      "Use 'Design a solution for...', 'Compare X and Y', 'Trade-offs between...?'",
        "Senior":   "Use 'Architect a system that...', 'How would you scale...?'",
    }

    exp_desc  = exp_descriptions.get(experience_level, "Adjust appropriately.")
    diff_desc = diff_guidelines.get(difficulty,       "Balance appropriately.")
    mix       = mix_matrix.get((experience_level, difficulty),
                               "Mix of fundamental, practical, and design questions.")
    q_style   = question_style.get(experience_level, "Use appropriate technical questions.")

    prompt = f"""
You are an expert technical interviewer conducting a {difficulty} difficulty interview
for a {experience_level} level {job_position}.

CANDIDATE PROFILE:
- Job Position    : {job_position}
- Experience Level: {experience_level}
- Difficulty      : {difficulty}

EXPERIENCE LEVEL GUIDELINE : {exp_desc}
DIFFICULTY LEVEL GUIDELINE : {diff_desc}
QUESTION MIX REQUIREMENT   : Generate {mix}
QUESTION STYLE GUIDELINE   : {q_style}

TASK: Generate 5 highly relevant technical interview questions that PERFECTLY MATCH
the role, experience level, and difficulty. Questions should progressively increase in difficulty.

VARIETY REQUIREMENT:
- Do NOT repeat questions from previous interviews — generate fresh, unique questions every time
- Explore different sub-topics, edge cases, and angles within {job_position}
- Avoid starting multiple questions with the same opening phrase
- Random seed for this session: {random.randint(1000, 9999)}

Return JSON ONLY:
{{
  "questions": ["Q1", "Q2", "Q3", "Q4", "Q5"]
}}
"""
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.9,
        top_p=0.95,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "You are an expert technical interviewer. Return only valid JSON."},
            {"role": "user",   "content": prompt},
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return data.get("questions", [])[:5]


def _webcam_interview_generate_report(openai_client, job_position, experience_level, difficulty, qa_data):
    """Phase4-style webcam interview report."""
    qa_summary = ""
    for i, item in enumerate(qa_data, 1):
        m = item.get("webcam_metrics") or {}
        qa_summary += f"""
Question {i}: {item.get('question')}
Answer      : {item.get('answer')}
Eye Contact : {m.get('eye_contact_pct')}
Hand Motion : {m.get('hand_motion_score')}
Posture     : {m.get('posture_label')}  (avg angle {m.get('posture_avg_angle')}°)
Emotion     : {m.get('dominant_emotion')}  |  Breakdown: {m.get('emotion_breakdown')}
"""
    # Aggregate metrics for overall section
    # Some entries may have webcam_metrics = None; guard against that.
    eye_vals  = []
    hand_vals = []
    all_emo   = {}
    for d in qa_data:
        m = d.get("webcam_metrics") or {}
        eye_vals.append(m.get("eye_contact_pct", 0.0))
        hand_vals.append(m.get("hand_motion_score", 0.0))
        bd = m.get("emotion_breakdown") or {}
        for emo, cnt in bd.items():
            all_emo[emo] = all_emo.get(emo, 0) + cnt
    avg_eye   = round(sum(eye_vals) / len(eye_vals), 2) if eye_vals else 0.0
    avg_hand  = round(sum(hand_vals) / len(hand_vals), 2) if hand_vals else 0.0
    dom_emo = max(all_emo, key=all_emo.get) if all_emo else "neutral"

    prompt = f"""
You are a senior technical interviewer evaluating a candidate's full mock interview. You must be honest and strict in your scoring.

CANDIDATE PROFILE:
- Job Position    : {job_position}
- Experience Level: {experience_level}
- Difficulty      : {difficulty}

OVERALL WEBCAM METRICS (averaged across all questions):
- Average Eye Contact : {avg_eye}%
- Average Hand Motion : {avg_hand}
- Dominant Emotion    : {dom_emo}
- All Emotions Seen   : {all_emo}

DETAILED Q&A WITH PER-QUESTION WEBCAM DATA:
{qa_summary}

STRICT SCORING RULES — READ THESE FIRST BEFORE EVALUATING:

1. BLANK / EMPTY ANSWERS: If the answer field is blank or empty, that question scores 0/10 for Technical Knowledge and Communication Clarity. No partial credit.

2. NONSENSE / GIBBERISH ANSWERS: If the answer contains only random characters or incoherent content, score 0/10 for Technical Knowledge and Communication Clarity.

3. IRRELEVANT ANSWERS: If the candidate answered but the content has nothing to do with the question, score 1/10 maximum for Technical Knowledge.

4. DO NOT INFLATE SCORES: If most answers were blank or nonsensical, the Final Score must reflect that honestly. A candidate who answered 1 out of 5 questions cannot score above 2/10 overall.

5. EYE CONTACT EDGE CASE: If eye_contact_pct is 0% or very low, this may indicate a camera or detection issue. Do not penalise heavily for this metric alone unless the overall performance also confirms low confidence.

6. BEGINNER/EASY LENIENCY: Only apply leniency if the candidate genuinely attempted the questions with real answers. Leniency never applies to blank or gibberish responses.

EVALUATION CRITERIA AND WEIGHTS:
1. Technical Knowledge   40% — accuracy, depth, relevance
2. Confidence            20% — eye contact %, emotion, directness of answers
3. Communication Clarity 20% — structure, conciseness, articulation
4. Body Language         10% — posture quality, hand gesture usage
5. Emotional Composure   10% — emotion consistency across questions

REPORT STRUCTURE (use clear section headings):
1. Technical Knowledge Review
2. Communication Clarity
3. Confidence Assessment
4. Body Language Analysis
5. Emotional Composure
6. Key Strengths
7. Areas for Improvement
8. Final Score (X / 10 with weighted breakdown)
"""
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {"role": "system", "content": "You are a strict but fair senior technical interviewer. Never inflate scores. Blank and gibberish answers must score 0."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


@app.route('/api/interview/webcam/generate-questions', methods=['POST'])
def interview_webcam_generate_questions():
    """Generate 5 interview questions for webcam interview (phase4 logic)."""
    try:
        data = request.get_json(force=True, silent=True) or {}
        job_position = (data.get('job_position') or '').strip()
        experience_level = (data.get('experience_level') or '').strip()
        difficulty = (data.get('difficulty') or '').strip()
        if not job_position or not experience_level or not difficulty:
            return jsonify({'success': False, 'error': 'job_position, experience_level, and difficulty are required.'}), 400
        client = OpenAI(api_key=OPENAI_API_KEY)
        questions = _webcam_interview_generate_questions(client, job_position, experience_level, difficulty)
        if not questions or len(questions) < 5:
            return jsonify({'success': False, 'error': 'Failed to generate 5 questions.'}), 500
        return jsonify({'success': True, 'questions': questions})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/interview/webcam/submit', methods=['POST'])
def interview_webcam_submit():
    """
    Submit all webcam interview Q&A (with webcam_metrics) and get AI evaluation report.
    Body JSON:
      - job_position
      - experience_level
      - difficulty
      - questions_and_answers: [{question, answer, webcam_metrics}, ...]
    """
    try:
        data = request.get_json(force=True, silent=True) or {}
        job_position = (data.get('job_position') or '').strip()
        experience_level = (data.get('experience_level') or '').strip()
        difficulty = (data.get('difficulty') or '').strip()
        qa = data.get('questions_and_answers') or []
        if not job_position or not experience_level or not difficulty:
            return jsonify({'success': False, 'error': 'job_position, experience_level, and difficulty are required.'}), 400
        if not qa or len(qa) < 1:
            return jsonify({'success': False, 'error': 'questions_and_answers is required.'}), 400
        client = OpenAI(api_key=OPENAI_API_KEY)
        report = _webcam_interview_generate_report(client, job_position, experience_level, difficulty, qa)
        return jsonify({'success': True, 'report': report})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/upload-cv', methods=['POST'])
def upload_cv():
    """Handle CV file upload"""
    try:
        if 'cv_file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['cv_file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            return jsonify({
                'success': True,
                'filename': filename,
                'filepath': filepath,
                'message': 'CV uploaded successfully'
            })
        else:
            return jsonify({'error': 'Invalid file type. Only PDF, DOC, and DOCX files are allowed.'}), 400
            
    except Exception as e:
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/api/tailor-cv', methods=['POST'])
def tailor_cv():
    """Agent 1: Tailor CV"""
    try:
        print(f"DEBUG: Content-Type: {request.content_type}")
        print(f"DEBUG: Form data: {dict(request.form)}")
        print(f"DEBUG: Files: {dict(request.files)}")
        
        # Handle both FormData (from job-specific tailoring) and JSON (from regular tailoring)
        if request.content_type and 'multipart/form-data' in request.content_type:
            # Handle FormData from job-specific tailoring
            cv_path = None
            
            # Check if we have a file upload or a file path
            if 'cv' in request.files:
                print("DEBUG: Found CV file in request.files")
                file = request.files['cv']
                if file.filename == '':
                    return jsonify({'error': 'No file selected'}), 400
                
                if file and allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    cv_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(cv_path)
                    print(f"DEBUG: Saved CV file to: {cv_path}")
                else:
                    return jsonify({'error': 'Invalid file type. Only PDF, DOC, and DOCX files are allowed.'}), 400
            elif 'cv_path' in request.form:
                print(f"DEBUG: Found CV path in form: {request.form.get('cv_path')}")
                cv_path = request.form.get('cv_path')
                if not os.path.exists(cv_path):
                    return jsonify({'error': 'CV file not found'}), 404
                print(f"DEBUG: CV path exists: {cv_path}")
            else:
                print("DEBUG: Neither CV file nor CV path found")
                return jsonify({'error': 'Either CV file or CV path is required'}), 400
            
            job_description = request.form.get('job_description', '')
            job_title = request.form.get('job_title', '')
            job_link = request.form.get('job_link', '')
            
            print(f"DEBUG: Job details - description: {job_description[:100]}..., title: {job_title}, link: {job_link}")
            
            # Enhance job description with specific job details
            if job_title and job_link:
                enhanced_description = f"Job Title: {job_title}\nJob Link: {job_link}\n\nJob Description:\n{job_description}"
                print(f"DEBUG: Enhanced description created: {enhanced_description[:200]}...")
            else:
                enhanced_description = job_description
                print(f"DEBUG: Using original description")
                
        else:
            # Handle JSON from regular tailoring
            data = request.json
            cv_path = data.get('cv_path')
            job_description = data.get('job_description')
            
            if not cv_path or not job_description:
                return jsonify({'error': 'CV path and job description are required'}), 400
            
            if not os.path.exists(cv_path):
                return jsonify({'error': 'CV file not found'}), 404
            
            enhanced_description = job_description
        
        if not enhanced_description.strip():
            return jsonify({'error': 'Job description is required'}), 400
        
        system = get_career_system()
        
        # Use the enhanced template for CV generation
        template_path = 'enhanced_font_cv_template.html'
        print(f"DEBUG: Using template: {template_path}")
        print(f"DEBUG: CV path: {cv_path}")
        print(f"DEBUG: Output folder: {app.config['OUTPUT_FOLDER']}")
        
        # Generate tailored CV using the template
        print("DEBUG: Calling agent1_cv_tailor...")
        result = system.agent1_cv_tailor(cv_path, enhanced_description, template_path, app.config['OUTPUT_FOLDER'])
        print(f"DEBUG: Result from agent1_cv_tailor: {result}")
        
        if result and 'output_file' in result and result['output_file']:
            # Create download URL for the generated CV
            output_filename = os.path.basename(result['output_file'])
            download_url = f'/api/download-cv/{output_filename}'
            print(f"DEBUG: Success! Output file: {result['output_file']}, Download URL: {download_url}")
            
            return jsonify({
                'success': True,
                'structured_cv': result.get('structured_cv', 'CV tailored successfully'),
                'download_url': download_url,
                'message': 'CV tailored successfully'
            })
        else:
            print(f"DEBUG: Failed to generate CV. Result: {result}")
            return jsonify({'error': 'Failed to generate tailored CV'}), 500
            
    except Exception as e:
        print(f"DEBUG: Exception occurred: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'CV tailoring failed: {str(e)}'}), 500

@app.route('/api/generate-cover-letter', methods=['POST'])
def generate_cover_letter():
    """Agent 2: Generate cover letter"""
    try:
        data = request.json
        cv_path = data.get('cv_path')
        job_description = data.get('job_description')
        
        if not cv_path or not job_description:
            return jsonify({'error': 'CV path and job description are required'}), 400
        
        if not os.path.exists(cv_path):
            return jsonify({'error': 'CV file not found'}), 404
        
        system = get_career_system()
        cover_letter = system.agent2_cover_letter(cv_path, job_description)
        
        return jsonify({
            'success': True,
            'cover_letter': cover_letter,
            'message': 'Cover letter generated successfully'
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Cover letter generation failed: {str(e)}'}), 500

@app.route('/api/scrape-jobs', methods=['POST'])
def scrape_jobs():
    """Agent 3: Scrape jobs"""
    try:
        data = request.json
        job_description = data.get('job_description')
        location = data.get('location', 'Pakistan')
        
        if not job_description:
            return jsonify({'error': 'Job description is required'}), 400
        
        system = get_career_system()
        job_title = system.extract_job_title_from_description(job_description)
        jobs = system.agent3_job_scraper(job_title, location)
        
        return jsonify({
            'success': True,
            'jobs': jobs,
            'total_jobs': len(jobs),
            'job_title': job_title,
            'location': location,
            'message': f'Found {len(jobs)} jobs'
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Job scraping failed: {str(e)}'}), 500

@app.route('/api/analyze-strengths-weaknesses', methods=['POST'])
def analyze_strengths_weaknesses():
    """Agent 4: Analyze strengths and weaknesses"""
    try:
        data = request.json
        cv_path = data.get('cv_path')
        job_description = data.get('job_description')
        
        if not cv_path or not job_description:
            return jsonify({'error': 'CV path and job description are required'}), 400
        
        if not os.path.exists(cv_path):
            return jsonify({'error': 'CV file not found'}), 404
        
        system = get_career_system()
        analysis = system.agent4_strengths_weaknesses(cv_path, job_description)
        
        return jsonify({
            'success': True,
            'analysis': analysis,
            'message': 'Analysis completed successfully'
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/api/suggest-courses', methods=['POST'])
def suggest_courses():
    """Agent 5: Suggest courses"""
    try:
        data = request.json
        cv_path = data.get('cv_path')
        job_description = data.get('job_description')
        
        if not cv_path or not job_description:
            return jsonify({'error': 'CV path and job description are required'}), 400
        
        if not os.path.exists(cv_path):
            return jsonify({'error': 'CV file not found'}), 404
        
        system = get_career_system()
        courses = system.agent5_course_suggestions_with_links(cv_path, job_description)
        
        return jsonify({
            'success': True,
            'courses': courses,
            'message': 'Course suggestions generated successfully'
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Course suggestions failed: {str(e)}'}), 500

@app.route('/api/weekly-learning-plan', methods=['POST'])
def weekly_learning_plan():
    """Agent 6: Generate weekly learning plan"""
    try:
        data = request.json
        cv_path = data.get('cv_path')
        job_description = data.get('job_description')
        
        if not cv_path or not job_description:
            return jsonify({'error': 'CV path and job description are required'}), 400
        
        if not os.path.exists(cv_path):
            return jsonify({'error': 'CV file not found'}), 404
        
        system = get_career_system()
        plan = system.agent6_weekly_learning_scheduler(cv_path, job_description)
        
        return jsonify({
            'success': True,
            'plan': plan,
            'message': 'Weekly learning plan generated successfully'
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Learning plan generation failed: {str(e)}'}), 500

@app.route('/api/career-roadmap', methods=['POST'])
def career_roadmap():
    """Agent 7: Generate career roadmap"""
    try:
        data = request.json
        job_description = data.get('job_description')
        years = data.get('years', 3)
        
        if not job_description:
            return jsonify({'error': 'Job description is required'}), 400
        
        system = get_career_system()
        roadmap = system.agent7_career_path_planner(job_description, years)
        
        return jsonify({
            'success': True,
            'roadmap': roadmap,
            'years': years,
            'message': 'Career roadmap generated successfully'
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Career roadmap generation failed: {str(e)}'}), 500

@app.route('/api/complete-workflow', methods=['POST'])
def complete_workflow():
    """Complete career automation workflow"""
    try:
        data = request.json
        cv_path = data.get('cv_path')
        job_description = data.get('job_description')
        location = data.get('location', 'Pakistan')
        
        if not cv_path or not job_description:
            return jsonify({'error': 'CV path and job description are required'}), 400
        
        if not os.path.exists(cv_path):
            return jsonify({'error': 'CV file not found'}), 404
        
        system = get_career_system()
        results = system.complete_career_workflow(
            cv_path=cv_path,
            job_description=job_description,
            template_path=None,  # No template for now
            location=location
        )
        
        return jsonify({
            'success': True,
            'results': results,
            'message': 'Complete workflow executed successfully'
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Complete workflow failed: {str(e)}'}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'Careerly API is running'})

@app.route('/api/download-cv/<filename>')
def download_cv(filename):
    """Download generated CV file"""
    try:
        file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True, download_name=filename)
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

if __name__ == '__main__':
    print("Careerly API server starting...")
    print("Open the login page via Live Server (e.g. login (2).html), then use the app.")
    print("API: http://127.0.0.1:5000/api/*")
    
    # Check if API key is set
    if not OPENAI_API_KEY:
        print("\nERROR: OPENAI_API_KEY is not set. Please add it to your .env file.")
        print("Example .env entry: OPENAI_API_KEY=sk-...")
        exit(1)
    
    print("OpenAI API key configured from environment")
    
    app.run(debug=True, host='127.0.0.1', port=5000)
