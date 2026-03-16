import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ==========================
# OPENAI CONFIG
# ==========================

API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
client = OpenAI(api_key=API_KEY)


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

    # ----------------------
    # PHASE 1
    # ----------------------

    def collect_user_inputs(self):

        print("\n===== Mock Interview Setup =====\n")

        self.job_position = input("Enter Job Position: ").strip()

        self.experience_level = input(
            "Enter Experience Level (Beginner / Junior / Mid / Senior): "
        ).strip()

        self.difficulty = input(
            "Enter Interview Difficulty (Easy / Medium / Hard): "
        ).strip()

        print("\nConfiguration Saved\n")

    # ----------------------
    # GENERATE QUESTIONS (ENHANCED)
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
        
        # Get the appropriate descriptions (with defaults if not found)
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
    # ASK QUESTIONS
    # ----------------------

    def conduct_interview(self):

        print("\n===== Interview Started =====\n")

        for index, question in enumerate(self.questions):

            print(f"\nQuestion {index+1}: {question}")

            answer = input("Your Answer: ")

            self.qa_data.append(
                {
                    "question": question,
                    "answer": answer
                }
            )

    # ----------------------
    # SAVE INTERVIEW DATA
    # ----------------------

    def save_interview_json(self):

        data = {
            "job_position": self.job_position,
            "experience_level": self.experience_level,
            "difficulty": self.difficulty,
            "questions_and_answers": self.qa_data
        }

        with open("interview_data.json", "w") as f:
            json.dump(data, f, indent=4)

        print("\nInterview data saved to interview_data.json")

    # ----------------------
    # GENERATE REPORT
    # ----------------------

    def generate_report(self):

        qa_text = json.dumps(self.qa_data, indent=2)

        prompt = f"""
You are a senior technical interviewer evaluating a candidate.

Candidate:
Job Position: {self.job_position}
Experience Level: {self.experience_level}
Interview Difficulty: {self.difficulty}

Interview Data:
{qa_text}

Evaluation Criteria:

1. Technical Knowledge
2. Grammar
3. Clarity
4. Confidence
5. Relevance

Important rule:
If experience level is Beginner or difficulty is Easy,
be less strict with scoring.

Generate a detailed report including:

- Technical Knowledge Review
- Grammar Review
- Clarity Assessment
- Confidence Assessment
- Relevance of Answers
- Suggestions for Improvement
- Final Score out of 10
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.3,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        report = response.choices[0].message.content

        with open("interview_report.txt", "w") as f:
            f.write(report)

        print("\n===== Interview Evaluation =====\n")

        print(report)


# ==========================
# MAIN PROGRAM
# ==========================

def main():

    system = MockInterviewSystem()

    # Phase 1
    system.collect_user_inputs()

    # Phase 2
    system.generate_questions()
    system.conduct_interview()
    system.save_interview_json()
    system.generate_report()


if __name__ == "__main__":
    main()