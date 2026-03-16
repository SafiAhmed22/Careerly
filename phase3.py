import json
import os
import numpy as np
import sounddevice as sd
import librosa

from scipy.io.wavfile import write
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import OpenAI

load_dotenv()

# ==========================
# OPENAI CONFIG
# ==========================

API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
client = OpenAI(api_key=API_KEY)


# ==========================
# VOICE UTILITIES
# ==========================

class VoiceProcessor:

    def __init__(self):

        print("Loading Whisper model...")
        
        # CHANGED: Better model for accuracy
        self.model = WhisperModel("small", compute_type="int8")

        self.filler_words = [
            "um",
            "uh",
            "like",
            "you know",
            "basically",
            "actually",
            "so"
        ]
        
        # ADDED: Common AI terms for post-processing
        self.ai_terms = {
            "activision": "artificial intelligence",
            "entirision": "intelligence",
            "mission": "machine",
            "relation": "regular",
            "overmanage": "overfitting",
            "one-manage": "when a",
            "train data": "training data",
            "keep out": "output"
        }

    # ----------------------
    # RECORD AUDIO
    # ----------------------

    def record_audio(self, filename):

        sample_rate = 16000

        print("\nPress ENTER to start recording")
        input()

        print("🎤 Recording... Press ENTER to stop")

        recording = []

        def callback(indata, frames, time, status):
            recording.append(indata.copy())

        stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            callback=callback
        )

        stream.start()

        input()

        stream.stop()
        stream.close()

        audio = np.concatenate(recording, axis=0)

        os.makedirs("audio", exist_ok=True)

        filepath = f"audio/{filename}"

        write(filepath, sample_rate, audio)

        return filepath

    # ----------------------
    # SPEECH → TEXT (IMPROVED)
    # ----------------------

    def transcribe(self, audio_path):
        """Transcribe with better accuracy + post-processing"""
        
        segments, info = self.model.transcribe(
            audio_path,
            language="en",
            beam_size=5,  # Better accuracy
            best_of=5     # Multiple samples
        )

        text = ""
        for seg in segments:
            text += seg.text + " "

        # Post-process common AI term errors
        cleaned_text = text.lower()
        for wrong, correct in self.ai_terms.items():
            cleaned_text = cleaned_text.replace(wrong, correct)
        
        return cleaned_text.strip()

    # ----------------------
    # PAUSE DETECTION
    # ----------------------

    def detect_pauses(self, audio, sr, silence_threshold=0.01, min_pause=0.3):
        """Detect pauses/silences in speech"""
        
        frame_length = int(0.025 * sr)
        hop_length = int(0.010 * sr)
        
        energy = librosa.feature.rms(y=audio, frame_length=frame_length, 
                                     hop_length=hop_length)[0]
        
        silent_frames = np.where(energy < silence_threshold)[0]
        
        if len(silent_frames) == 0:
            return []
        
        pauses = []
        start = silent_frames[0]
        prev = start
        
        for i in silent_frames[1:]:
            if i > prev + 2:
                duration = (prev - start + 1) * hop_length / sr
                if duration >= min_pause:
                    pauses.append({
                        "start": start * hop_length / sr,
                        "end": prev * hop_length / sr,
                        "duration": duration
                    })
                start = i
            prev = i
        
        duration = (prev - start + 1) * hop_length / sr
        if duration >= min_pause:
            pauses.append({
                "start": start * hop_length / sr,
                "end": prev * hop_length / sr,
                "duration": duration
            })
        
        return pauses

    def analyze_pauses(self, pauses, total_duration):
        """Analyze pause patterns"""
        if not pauses:
            return {
                "count": 0,
                "total_pause_duration": 0,
                "avg_pause_duration": 0,
                "pause_frequency": 0,
                "assessment": "No significant pauses - fluent speech"
            }
        
        total_pause = sum(p["duration"] for p in pauses)
        avg_pause = total_pause / len(pauses)
        minutes = total_duration / 60
        freq = len(pauses) / minutes if minutes > 0 else 0
        
        if len(pauses) < 3:
            assessment = "Good flow - minimal pauses"
        elif len(pauses) < 6:
            assessment = "Occasional pauses - normal"
        elif len(pauses) < 10:
            assessment = "Frequent pauses - may indicate hesitation"
        else:
            assessment = "Many pauses - uncertain or thinking too much"
        
        return {
            "count": len(pauses),
            "total_pause_duration": round(total_pause, 2),
            "avg_pause_duration": round(avg_pause, 2),
            "pause_frequency": round(freq, 2),
            "assessment": assessment
        }

    # ----------------------
    # SPEECH CLARITY ASSESSMENT (IMPROVED)
    # ----------------------

    def assess_speech_clarity(self, transcript, audio, sr, pauses, filler_count):
        """Assess speech clarity based on multiple factors including content quality"""
        
        clarity_score = 0
        factors = []
        
        # Factor 1: Filler words
        words = transcript.split()
        word_count = len(words) if words else 1
        filler_percentage = (filler_count / word_count) * 100
        
        if filler_percentage < 2:
            clarity_score += 3
            factors.append("few fillers")
        elif filler_percentage < 5:
            clarity_score += 2
            factors.append("some fillers")
        else:
            clarity_score += 1
            factors.append("many fillers")
        
        # Factor 2: Pauses
        if len(pauses) < 3:
            clarity_score += 3
            factors.append("smooth flow")
        elif len(pauses) < 6:
            clarity_score += 2
            factors.append("occasional pauses")
        else:
            clarity_score += 1
            factors.append("frequent pauses")
        
        # Factor 3: Pronunciation (MFCC variance)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        mfcc_var = np.var(mfcc)
        
        if mfcc_var > 100:
            clarity_score += 2
            factors.append("clear articulation")
        else:
            clarity_score += 1
            factors.append("unclear articulation")
        
        # NEW FACTOR 4: Content coherence (answer length)
        if word_count < 5:
            clarity_score -= 1  # Penalty for too short
            factors.append("too brief")
        elif word_count < 10:
            clarity_score += 1
            factors.append("minimal answer")
        else:
            clarity_score += 2
            factors.append("adequate length")
        
        # Final classification with adjusted thresholds
        if clarity_score >= 8:
            level = "Clear"
        elif clarity_score >= 5:
            level = "Slightly unclear"
        else:
            level = "Unclear"
        
        return {
            "level": level,
            "score": clarity_score,
            "factors": factors
        }

    # ----------------------
    # CONFIDENCE SCORE (IMPROVED with content)
    # ----------------------

    def calculate_confidence_score(self, pace_score, filler_score, pause_score, tone_score, content_score=0.5):
        """Calculate weighted confidence score including content quality"""
        
        weights = {
            "pace": 0.20,
            "filler": 0.20,
            "pause": 0.20,
            "tone": 0.20,
            "content": 0.20  # NEW: Content quality affects confidence
        }
        
        confidence_raw = (
            pace_score * weights["pace"] +
            filler_score * weights["filler"] +
            pause_score * weights["pause"] +
            tone_score * weights["tone"] +
            content_score * weights["content"]
        )
        
        confidence_score = round(confidence_raw * 10, 1)
        
        if confidence_score >= 8:
            level = "High"
        elif confidence_score >= 6:
            level = "Medium-High"
        elif confidence_score >= 4:
            level = "Medium"
        elif confidence_score >= 2:
            level = "Medium-Low"
        else:
            level = "Low"
        
        return {
            "score": confidence_score,
            "level": level
        }

    # ----------------------
    # VOICE ANALYSIS (UPDATED)
    # ----------------------

    def analyze_voice(self, audio_path, transcript):

        audio, sr = librosa.load(audio_path)

        duration = librosa.get_duration(y=audio, sr=sr)

        words = transcript.split()

        word_count = len(words)

        minutes = duration / 60 if duration > 0 else 1

        wpm = word_count / minutes

        # 1. SPEECH PACE
        if wpm < 100:
            pace = "Slow"
            pace_score = 0.4
        elif wpm < 140:
            pace = "Normal"
            pace_score = 0.8
        elif wpm < 180:
            pace = "Moderate-Fast"
            pace_score = 0.7
        else:
            pace = "Fast"
            pace_score = 0.5

        # 2. FILLER WORDS
        filler_count = 0
        lower_text = transcript.lower()

        for word in self.filler_words:
            filler_count += lower_text.count(word)

        if filler_count < 2:
            filler_score = 1.0
            filler_assessment = "Few"
        elif filler_count < 5:
            filler_score = 0.7
            filler_assessment = "Some"
        elif filler_count < 10:
            filler_score = 0.4
            filler_assessment = "Noticeable"
        else:
            filler_score = 0.2
            filler_assessment = "Excessive"

        # 3. PITCH AND TONE ANALYSIS
        pitch = librosa.yin(audio, fmin=50, fmax=300)

        avg_pitch = float(np.mean(pitch))
        pitch_std = float(np.std(pitch))

        # Tone classification
        if pitch_std < 15:
            tone = "Monotone"
            tone_score = 0.3
        elif pitch_std < 30:
            tone = "Neutral"
            tone_score = 0.6
        elif pitch_std < 50:
            tone = "Expressive"
            tone_score = 0.8
        else:
            tone = "Variable"
            tone_score = 0.5

        # Pitch level
        if avg_pitch < 120:
            pitch_level = "Low"
        elif avg_pitch < 160:
            pitch_level = "Medium-Low"
        elif avg_pitch < 200:
            pitch_level = "Medium"
        elif avg_pitch < 240:
            pitch_level = "Medium-High"
        else:
            pitch_level = "High"

        # 4. PAUSE DETECTION
        pauses = self.detect_pauses(audio, sr)
        pause_analysis = self.analyze_pauses(pauses, duration)

        # Pause score
        if pause_analysis["count"] < 3:
            pause_score = 0.9
        elif pause_analysis["count"] < 6:
            pause_score = 0.7
        elif pause_analysis["count"] < 10:
            pause_score = 0.5
        else:
            pause_score = 0.3

        # 5. SPEECH CLARITY
        clarity_result = self.assess_speech_clarity(
            transcript, audio, sr, pauses, filler_count
        )

        # 6. CONTENT QUALITY SCORE (NEW - based on answer length)
        if word_count < 5:
            content_score = 0.3  # Too short
        elif word_count < 10:
            content_score = 0.5  # Minimal
        elif word_count < 20:
            content_score = 0.7  # Adequate
        else:
            content_score = 0.9  # Good length

        # 7. CONFIDENCE SCORE (with content)
        confidence_result = self.calculate_confidence_score(
            pace_score=pace_score,
            filler_score=filler_score,
            pause_score=pause_score,
            tone_score=tone_score,
            content_score=content_score
        )

        # 8. BACKGROUND NOISE
        rms = librosa.feature.rms(y=audio)
        noise_level = float(np.mean(rms))

        if noise_level < 0.02:
            noise = "Low"
        elif noise_level < 0.05:
            noise = "Medium"
        else:
            noise = "High"

        # Return ALL metrics as requested
        return {
            "tone": tone,
            "pitch": pitch_level,
            "speech_pace": pace,
            "words_per_minute": round(wpm, 2),
            "filler_words": filler_count,
            "filler_assessment": filler_assessment,
            "speech_clarity": clarity_result["level"],
            "confidence": confidence_result["level"],
            "confidence_score": confidence_result["score"],
            "background_noise": noise,
            "pause_count": pause_analysis["count"],
            "pause_assessment": pause_analysis["assessment"]
        }


# ==========================
# MOCK INTERVIEW SYSTEM
# ==========================

class MockInterviewSystem:

    def __init__(self):

        self.job_position = ""
        self.experience_level = ""
        self.difficulty = ""

        self.questions = []

        self.qa_data = []

        self.voice = VoiceProcessor()

    # ----------------------
    # PHASE 1
    # ----------------------

    def collect_user_inputs(self):

        print("\n===== Mock Interview Setup =====\n")

        self.job_position = input("Enter Job Position: ")

        self.experience_level = input(
            "Enter Experience Level (Beginner / Junior / Mid / Senior): "
        )

        self.difficulty = input(
            "Enter Interview Difficulty (Easy / Medium / Hard): "
        )

    # ----------------------
    # GENERATE QUESTIONS (ENHANCED FROM PHASE 2)
    # ----------------------

    def generate_questions(self):

        # Define experience level descriptions
        exp_level_descriptions = {
            "Beginner": "Has theoretical knowledge but limited practical experience. Focus on fundamentals and basic concepts.",
            "Junior": "Has 1-2 years of experience. Can handle implementation tasks with guidance. Mix of fundamentals and practical scenarios.",
            "Mid": "Has 3-5 years of experience. Works independently. Focus on system design, trade-offs, and real-world scenarios.",
            "Senior": "Has 5+ years of experience. Leads projects and mentors others. Focus on architecture, scaling, and complex problem-solving."
        }
        
        # Define difficulty level guidelines
        difficulty_guidelines = {
            "Easy": "Questions should test basic understanding. No complex scenarios. Focus on definitions and simple use cases.",
            "Medium": "Questions should test practical knowledge. Include scenario-based questions. Expect some depth in answers.",
            "Hard": "Questions should test deep expertise. Include system design, trade-off analysis, and complex problem-solving."
        }
        
        # Get the appropriate descriptions
        exp_desc = exp_level_descriptions.get(self.experience_level, "Adjust questions appropriately based on this experience level.")
        difficulty_desc = difficulty_guidelines.get(self.difficulty, "Balance questions appropriately for this difficulty level.")
        
        # Determine question mix based on experience and difficulty
        mix_guideline = ""
        if self.experience_level == "Beginner" and self.difficulty == "Easy":
            mix_guideline = "5 fundamental/conceptual questions"
        elif self.experience_level == "Beginner" and self.difficulty == "Medium":
            mix_guideline = "4 fundamental + 1 practical scenario question"
        elif self.experience_level == "Beginner" and self.difficulty == "Hard":
            mix_guideline = "3 fundamental + 2 practical scenario questions"
        elif self.experience_level == "Junior" and self.difficulty == "Easy":
            mix_guideline = "4 fundamental + 1 practical scenario question"
        elif self.experience_level == "Junior" and self.difficulty == "Medium":
            mix_guideline = "3 fundamental + 2 practical scenario questions"
        elif self.experience_level == "Junior" and self.difficulty == "Hard":
            mix_guideline = "2 fundamental + 3 practical scenario questions"
        elif self.experience_level == "Mid" and self.difficulty == "Easy":
            mix_guideline = "3 fundamental + 2 practical scenario questions"
        elif self.experience_level == "Mid" and self.difficulty == "Medium":
            mix_guideline = "2 fundamental + 3 practical scenario questions"
        elif self.experience_level == "Mid" and self.difficulty == "Hard":
            mix_guideline = "1 fundamental + 2 system design + 2 complex scenario questions"
        elif self.experience_level == "Senior" and self.difficulty == "Easy":
            mix_guideline = "2 fundamental + 3 practical scenario questions"
        elif self.experience_level == "Senior" and self.difficulty == "Medium":
            mix_guideline = "1 fundamental + 2 system design + 2 complex scenario questions"
        elif self.experience_level == "Senior" and self.difficulty == "Hard":
            mix_guideline = "1 fundamental + 2 system design + 2 architecture/scalability questions"
        else:
            mix_guideline = "Mix of fundamental, practical, and design questions appropriate for this combination"
        
        # Question type examples based on level
        question_type_guidelines = {
            "Beginner": "Use questions starting with: 'What is...?', 'Explain the concept of...', 'What's the difference between X and Y?'",
            "Junior": "Use questions like: 'How would you implement...?', 'Describe a situation where you used...', 'What approach would you take to...?'",
            "Mid": "Use questions like: 'Design a solution for...', 'Compare X and Y for...', 'How would you optimize...', 'What are the trade-offs between...?'",
            "Senior": "Use questions like: 'Architect a system that...', 'What are the trade-offs between...', 'How would you scale...', 'Design a distributed...'"
        }
        
        question_type = question_type_guidelines.get(self.experience_level, "Use appropriate technical questions for this role.")
        
        prompt = f"""
You are an expert technical interviewer conducting a {self.difficulty} difficulty interview for a {self.experience_level} level {self.job_position}.

CANDIDATE PROFILE:
- Job Position: {self.job_position}
- Experience Level: {self.experience_level}
- Interview Difficulty: {self.difficulty}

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
1. The job position ({self.job_position})
2. The experience level ({self.experience_level})
3. The difficulty level ({self.difficulty})

IMPORTANT RULES:
- Questions must be SPECIFIC to {self.job_position} role (not generic questions that could apply to any role)
- Adjust complexity based on {self.experience_level} level
- Match depth to {self.difficulty} difficulty
- Questions should progressively increase in difficulty (start easier, get harder)
- Include a mix of theory and practical application
- For Senior level, include questions about trade-offs, scalability, and architecture
- For Hard difficulty, include questions that require deep expertise and problem-solving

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

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.4,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are an expert technical interviewer. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ]
        )

        content = response.choices[0].message.content

        data = json.loads(content)

        self.questions = data["questions"]
        
        # Display what kind of questions were generated
        print(f"\n✅ Generated {len(self.questions)} {self.difficulty} difficulty questions for {self.experience_level} level {self.job_position}")

    # ----------------------
    # VOICE INTERVIEW
    # ----------------------

    def conduct_voice_interview(self):

        print("\n===== Voice Interview Started =====")

        for i, question in enumerate(self.questions):

            print(f"\nQuestion {i+1}: {question}")

            audio_file = self.voice.record_audio(f"answer_{i+1}.wav")

            print("\nTranscribing speech...")

            transcript = self.voice.transcribe(audio_file)

            print("\nYour Answer:")
            print(transcript)

            voice_metrics = self.voice.analyze_voice(
                audio_file,
                transcript
            )

            print("\nVoice Analysis:")

            for k, v in voice_metrics.items():
                print(f"{k}: {v}")

            self.qa_data.append(
                {
                    "question": question,
                    "transcript": transcript,
                    "voice_analysis": voice_metrics
                }
            )

    # ----------------------
    # SAVE DATA
    # ----------------------

    def save_interview_json(self):

        data = {
            "job_position": self.job_position,
            "experience_level": self.experience_level,
            "difficulty": self.difficulty,
            "questions_and_answers": self.qa_data
        }

        with open("voice_interview_data.json", "w") as f:
            json.dump(data, f, indent=4)

    # ----------------------
    # GENERATE REPORT
    # ----------------------

    def generate_report(self):

        # Get all voice metrics from all answers
        all_metrics = []
        for item in self.qa_data:
            metrics = item["voice_analysis"]
            all_metrics.append({
                "question": item["question"][:50] + "...",
                "tone": metrics["tone"],
                "pitch": metrics["pitch"],
                "speech_pace": metrics["speech_pace"],
                "words_per_minute": metrics["words_per_minute"],
                "filler_words": metrics["filler_words"],
                "filler_assessment": metrics["filler_assessment"],
                "speech_clarity": metrics["speech_clarity"],
                "confidence": metrics["confidence"],
                "confidence_score": metrics["confidence_score"],
                "background_noise": metrics["background_noise"],
                "pause_count": metrics["pause_count"],
                "pause_assessment": metrics["pause_assessment"]
            })

        qa_text = json.dumps(self.qa_data, indent=2)
        metrics_summary = json.dumps(all_metrics, indent=2)

        prompt = f"""
You are evaluating a voice interview. Below is the interview data AND detailed voice analysis metrics.

==========================================
INTERVIEW DETAILS
==========================================
Job Position: {self.job_position}
Experience Level: {self.experience_level}
Difficulty: {self.difficulty}

==========================================
VOICE METRICS SUMMARY (PER QUESTION)
==========================================
{metrics_summary}

==========================================
FULL INTERVIEW DATA
==========================================
{qa_text}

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

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        report = response.choices[0].message.content

        with open("voice_interview_report.txt", "w") as f:
            f.write(report)

        print("\n===== FINAL REPORT =====\n")

        print(report)


# ==========================
# MAIN
# ==========================

def main():

    system = MockInterviewSystem()

    system.collect_user_inputs()

    system.generate_questions()

    system.conduct_voice_interview()

    system.save_interview_json()

    system.generate_report()


if __name__ == "__main__":
    main()