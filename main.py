import os
import json
import time
import random
import logging
import re
from datetime import datetime
from urllib.parse import urljoin, quote, urlparse
import urllib.parse

# Document processing (It can process both pdf or word)
from docx import Document
import PyPDF2

# Web scraping
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException

# Template rendering and PDF generation
from jinja2 import Environment, FileSystemLoader

# PDF generation libraries will be imported when needed (lazy loading)

# Text similarity
from rapidfuzz import fuzz

# OpenAI Integration
from openai import OpenAI
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

#This includes the main workflow
class CareerAutomationSystem:
    """
    Complete career automation system that integrates all agents:
    - Agent 1: CV Tailoring
    - Agent 2: Cover Letter Generation
    - Agent 3: Job Scraping
    - Agent 4: Strengths/Weaknesses Analysis
    - Agent 5: Course Suggestions
    - Agent 6: Weekly Learning Plan
    - Agent 7: Career Roadmap Planning
    """
    
    def __init__(self, openai_api_key):
        """Initialize the system with OpenAI API"""
        # Configure OpenAI
        self.client = OpenAI(api_key=openai_api_key)
        self.model = "gpt-4o-mini"  # Using GPT-4o-mini model
        
        # Initialize web scraping session
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        })
        
        # Setup Chrome options for Selenium
        options = webdriver.ChromeOptions()
        options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option('useAutomationExtension', False)
        
        self.driver = webdriver.Chrome(options=options)
        self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        
        # Pakistani job sites configuration
        self.newspapers = {
            'Dawn': {
                'base_url': 'https://www.dawn.com',
                'jobs_url': 'https://www.dawn.com/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"], a[href*="employment"]',
                    'job_titles': 'h1, h2, h3, .title, .headline',
                    'job_details': '.content, .description, .summary'
                }
            },
            'The Express Tribune': {
                'base_url': 'https://tribune.com.pk',
                'jobs_url': 'https://tribune.com.pk/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            },
            'The News International': {
                'base_url': 'https://www.thenews.com.pk',
                'jobs_url': 'https://www.thenews.com.pk/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            },
            'Daily Times': {
                'base_url': 'https://dailytimes.com.pk',
                'jobs_url': 'https://dailytimes.com.pk/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            },
            'The Nation': {
                'base_url': 'https://nation.com.pk',
                'jobs_url': 'https://nation.com.pk/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            },
            'Business Recorder': {
                'base_url': 'https://www.brecorder.com',
                'jobs_url': 'https://www.brecorder.com/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            },
            'Pakistan Today': {
                'base_url': 'https://www.pakistantoday.com.pk',
                'jobs_url': 'https://www.pakistantoday.com.pk/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            },
            'The Frontier Post': {
                'base_url': 'https://thefrontierpost.com',
                'jobs_url': 'https://thefrontierpost.com/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            },
            'Daily Pakistan': {
                'base_url': 'https://en.dailypakistan.com.pk',
                'jobs_url': 'https://en.dailypakistan.com.pk/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            },
            'ARY News': {
                'base_url': 'https://arynews.tv',
                'jobs_url': 'https://arynews.tv/jobs',
                'selectors': {
                    'job_links': 'a[href*="job"], a[href*="career"]',
                    'job_titles': 'h1, h2, h3, .title',
                    'job_details': '.content, .description'
                }
            }
        }

    def ask_openai(self, prompt: str) -> str:
        """Send a prompt to OpenAI GPT-4o-mini and return response"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert career consultant and resume writer."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=2000
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error querying OpenAI model: {e}")
            return None

    # ================== DOCUMENT PROCESSING ==================
    
    def extract_text_from_docx(self, cv_path):
        """Extract text from DOCX file"""
        doc = Document(cv_path)
        text = []
        for para in doc.paragraphs:
            if para.text.strip():
                text.append(para.text.strip())
        return "\n".join(text)

    def extract_text_from_pdf(self, cv_path):
        """Extract text from PDF file"""
        text = []
        with open(cv_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                content = page.extract_text()
                if content:
                    text.append(content.strip())
        return "\n".join(text)

    def extract_cv_text(self, cv_path):
        """Extract text from CV file (supports PDF and DOCX)"""
        ext = os.path.splitext(cv_path)[1].lower()
        if ext == ".docx":
            return self.extract_text_from_docx(cv_path)
        elif ext == ".pdf":
            return self.extract_text_from_pdf(cv_path)
        else:
            raise ValueError("Unsupported file format! Only PDF or DOCX allowed.")

    # ================== AGENT 1: CV TAILORING ==================
    
    def tailor_cv_with_openai(self, cv_text, job_description):
        """Agent 1: Tailor CV using OpenAI GPT-4o-mini with dynamic section detection"""
        prompt = f"""
You are an expert ATS-optimized resume writer with 15+ years of experience. Your task is to strategically tailor the existing CV to maximize match with the job description while maintaining authenticity.

CRITICAL INSTRUCTIONS:
1. PRESERVE the person's actual experience and qualifications - DO NOT fabricate or exaggerate
2. OPTIMIZE language to match job description keywords and requirements
3. REORDER and EMPHASIZE experiences that best match the target role
4. QUANTIFY achievements where possible using metrics from the original CV
5. Use ATS-friendly formatting and industry-standard terminology
6. DETECT and PRESERVE every section that exists in the original CV - do NOT merge sections together or drop any section
7. NEVER put content from one section into another section (e.g. publications must never appear under projects)

TARGET JOB DESCRIPTION:
{job_description}

ORIGINAL CV CONTENT:
{cv_text}

TAILORING STRATEGY:
- Extract and highlight the most relevant experiences first
- Mirror the job description's language and keywords naturally
- Emphasize transferable skills that match the role requirements
- Restructure bullet points to lead with impact and results
- Include industry-specific terminology from the job posting
- Ensure skills section directly addresses job requirements
- Optimize summary to position candidate as ideal fit

SECTION DETECTION RULES:
- Scan the original CV and identify every section heading that exists (e.g. Experience, Education, Skills, Publications, Projects, Certifications, Awards, Volunteer Work, Languages, References, etc.)
- Only include sections that genuinely exist in the original CV
- Do NOT create sections that are not in the original CV
- Each section must keep its own content - never mix content between sections
- For "type": use "paragraph" only for Summary/Objective/Profile sections; use "list" for all other sections
- For "skills" type sections use "skills" as the type so they render in a grid layout

Return ONLY valid JSON in this exact format (no explanations, code blocks, or markdown):
{{
  "NAME": "Extract exact name from original CV",
  "CONTACT": "Extract and format: email • phone • LinkedIn • location",
  "sections": [
    {{
      "title": "Professional Summary",
      "type": "paragraph",
      "content": "Write 3-4 line compelling summary tailored to the job description"
    }},
    {{
      "title": "Skills",
      "type": "skills",
      "content": ["Skill 1", "Skill 2", "Skill 3"]
    }},
    {{
      "title": "Experience",
      "type": "list",
      "content": [
        "Job Title at Company Name (Start-End dates): Achievement-focused description with keywords from job posting",
        "Job Title at Company Name (Start-End dates): Achievement-focused description"
      ]
    }},
    {{
      "title": "Education",
      "type": "list",
      "content": [
        "Degree, Institution, Year — relevant honors or achievements"
      ]
    }}
  ]
}}

IMPORTANT: The sections array above is just an example structure. You must replace it entirely with the actual sections detected from the original CV. Every section in the original CV must appear in the output as its own entry in the sections array.
"""

        response = self.ask_openai(prompt)

        # Parse JSON response
        try:
            structured = json.loads(response)
        except Exception:
            try:
                # Fallback: extract JSON portion only
                start = response.find("{")
                end = response.rfind("}") + 1
                structured = json.loads(response[start:end])
            except Exception as e:
                raise ValueError(f"OpenAI did not return valid JSON.\nResponse:\n{response}") from e

        # Ensure required top-level keys exist
        if "NAME" not in structured:
            structured["NAME"] = ""
        if "CONTACT" not in structured:
            structured["CONTACT"] = ""
        if "sections" not in structured or not isinstance(structured["sections"], list):
            structured["sections"] = []

        # Validate each section has required fields
        for section in structured["sections"]:
            if "title" not in section:
                section["title"] = "Section"
            if "type" not in section:
                section["type"] = "list"
            if "content" not in section:
                section["content"] = []

        return structured

    def render_template(self, data, template_path):
        """Render CV data dynamically based on detected sections with enhanced modern styling"""
        
        css = """
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        * { 
            margin: 0; 
            padding: 0; 
            box-sizing: border-box; 
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            line-height: 1.5;
            color: #1a1e24;
            background: #f3f4f6;
            padding: 30px 20px;
            font-weight: 400;
        }

        .cv-container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            box-shadow: 0 20px 40px -10px rgba(0,0,0,0.15);
            border-radius: 16px;
            overflow: hidden;
        }

        /* Header with gradient background */
        .header {
            background: linear-gradient(135deg, #0a1929 0%, #1a2b3f 100%);
            padding: 40px 50px;
            color: white;
        }

        .name {
            font-family: 'Inter', sans-serif;
            font-size: 42px;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 12px;
            color: white;
            line-height: 1.2;
        }

        .contact-info {
            font-family: 'Inter', sans-serif;
            font-size: 14px;
            font-weight: 400;
            color: rgba(255,255,255,0.8);
            line-height: 1.6;
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
        }

        .contact-info span {
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }

        /* Main content area */
        .content {
            padding: 40px 50px;
            background: white;
        }

        /* Section styling */
        .section {
            margin-bottom: 35px;
        }

        .section:last-child {
            margin-bottom: 0;
        }

        .section-title {
            font-family: 'Inter', sans-serif;
            font-size: 18px;
            font-weight: 700;
            letter-spacing: 0.5px;
            color: #0a1929;
            margin-bottom: 20px;
            padding-bottom: 8px;
            border-bottom: 3px solid #e5e9f0;
            position: relative;
        }

        .section-title::after {
            content: '';
            position: absolute;
            bottom: -3px;
            left: 0;
            width: 60px;
            height: 3px;
            background: #2563eb;
        }

        /* Summary/paragraph sections */
        .section-content.paragraph {
            font-family: 'Inter', sans-serif;
            font-size: 15px;
            font-weight: 400;
            line-height: 1.7;
            color: #2d3a4f;
            background: #f8fafc;
            padding: 20px;
            border-radius: 12px;
            border-left: 4px solid #2563eb;
        }

        /* Skills grid with tag styling */
        .skills-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }

        .skill-item {
            font-family: 'Inter', sans-serif;
            font-size: 14px;
            font-weight: 500;
            color: #0a1929;
            background: #f0f4f8;
            padding: 6px 16px;
            border-radius: 30px;
            transition: all 0.2s;
            border: 1px solid #e0e7ef;
            display: inline-block;
        }

        .skill-item:hover {
            background: #e0e7ef;
            transform: translateY(-1px);
        }

        /* List items (Experience, Education, etc.) */
        .list-item {
            font-family: 'Inter', sans-serif;
            font-size: 14px;
            font-weight: 400;
            line-height: 1.7;
            color: #2d3a4f;
            margin-bottom: 20px;
            padding-bottom: 20px;
            border-bottom: 1px solid #eef2f6;
            position: relative;
            padding-left: 20px;
        }

        .list-item:last-child {
            border-bottom: none;
            margin-bottom: 0;
            padding-bottom: 0;
        }

        .list-item::before {
            content: '•';
            color: #2563eb;
            font-weight: bold;
            position: absolute;
            left: 0;
        }

        /* Job titles in experience */
        .list-item strong, 
        .list-item b {
            color: #0a1929;
            font-weight: 600;
            display: block;
            margin-bottom: 5px;
            font-size: 16px;
        }

        /* Company names */
        .list-item em {
            color: #4b5565;
            font-style: normal;
            font-weight: 500;
            display: inline-block;
            margin-right: 10px;
        }

        /* Dates */
        .list-item .date {
            color: #6b7b8f;
            font-size: 13px;
            font-weight: 400;
            display: inline-block;
            background: #f0f4f8;
            padding: 2px 8px;
            border-radius: 16px;
            margin-left: 8px;
        }

        /* Responsive design */
        @media (max-width: 768px) {
            body { padding: 15px; }
            .header { padding: 30px 25px; }
            .content { padding: 30px 25px; }
            .name { font-size: 32px; }
            .contact-info { flex-direction: column; gap: 10px; }
            .skills-grid { gap: 8px; }
            .skill-item { font-size: 13px; padding: 5px 12px; }
        }

        @media print {
            body { 
                background: white; 
                padding: 0; 
                -webkit-print-color-adjust: exact; 
                print-color-adjust: exact; 
            }
            .cv-container { 
                box-shadow: none; 
                border-radius: 0;
            }
            .header {
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
            }
        }
        """

        def build_section_html(section):
            title = section.get("title", "Section")
            stype = section.get("type", "list")
            content = section.get("content", [])

            # Format content based on type
            if stype == "paragraph":
                body = f'<div class="section-content paragraph">{content}</div>'

            elif stype == "skills":
                if isinstance(content, list):
                    # Format skills as tags/badges
                    items = "".join(f'<span class="skill-item">{item}</span>' for item in content)
                else:
                    # If skills is a string, split by commas or similar
                    if isinstance(content, str) and ',' in content:
                        skill_list = [s.strip() for s in content.split(',')]
                    else:
                        skill_list = [str(content)]
                    items = "".join(f'<span class="skill-item">{item}</span>' for item in skill_list)
                body = f'<div class="skills-grid">{items}</div>'

            else:  # list type for experience, education, etc.
                if isinstance(content, list):
                    # Format each list item with enhanced styling
                    formatted_items = []
                    for item in content:
                        # Try to detect and format job titles, companies, dates
                        formatted_item = item
                        
                        # Check if item contains common patterns
                        if ' at ' in item.lower():
                            parts = item.split(' at ', 1)
                            if len(parts) == 2:
                                title_part = parts[0]
                                rest = parts[1]
                                # Check if rest contains parentheses (likely dates)
                                if '(' in rest and ')' in rest:
                                    company, date = rest.rsplit('(', 1)
                                    date = '(' + date
                                    formatted_item = f'<strong>{title_part}</strong> <em>at {company.strip()}</em> <span class="date">{date}</span>'
                                else:
                                    formatted_item = f'<strong>{title_part}</strong> <em>at {rest}</em>'
                        
                        formatted_items.append(f'<div class="list-item">{formatted_item}</div>')
                    
                    items = "".join(formatted_items)
                else:
                    # Single item
                    items = f'<div class="list-item">{content}</div>'
                
                body = f'<div class="section-content">{items}</div>'

            return f"""
        <div class="section">
            <h2 class="section-title">{title}</h2>
            {body}
        </div>"""

        sections_html = "".join(build_section_html(s) for s in data.get("sections", []))

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{data.get('NAME', 'Professional CV')}</title>
    <style>{css}</style>
</head>
<body>
    <div class="cv-container">
        <div class="header">
            <h1 class="name">{data.get('NAME', '')}</h1>
            <div class="contact-info">
                {self._format_contact_info(data.get('CONTACT', ''))}
            </div>
        </div>
        <div class="content">
            {sections_html}
        </div>
    </div>
</body>
</html>"""

    def _format_contact_info(self, contact_str):
        """Format contact info with icons (optional) or better spacing"""
        if not contact_str:
            return ""
        
        # Split by common separators
        parts = [p.strip() for p in contact_str.split('•') if p.strip()]
        
        # If you want to add icons (optional - requires Font Awesome)
        # You can add Font Awesome CDN in the head section if you want icons
        
        formatted = ""
        for part in parts:
            formatted += f'<span>{part}</span>'
        
        return formatted

    def html_to_pdf(self, html_content, output_path):
        """Convert HTML to PDF"""
        try:
            # Try WeasyPrint first
            try:
                from weasyprint import HTML
                HTML(string=html_content).write_pdf(output_path)
                logger.info(f"CV saved at: {output_path}")
                return output_path
            except ImportError:
                pass
            
            # Try pdfkit as fallback
            try:
                import pdfkit
                pdfkit.from_string(html_content, output_path)
                logger.info(f"CV saved at: {output_path}")
                return output_path
            except ImportError:
                pass
            
            # Save as HTML if no PDF libraries available
            html_path = output_path.replace('.pdf', '.html')
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            logger.info(f"PDF generation not available. HTML saved at: {html_path}")
            return html_path
            
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            # Fallback to HTML
            html_path = output_path.replace('.pdf', '.html')
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            logger.info(f"Fallback: HTML saved at: {html_path}")
            return html_path

    def structured_cv_to_docx(self, structured_cv: dict, output_path: str) -> str:
        """
        Convert structured CV JSON into a DOCX file.
        This is used so the tailored CV can be downloaded as a Word document.
        """
        doc = Document()

        data = structured_cv or {}
        name = (data.get("NAME") or "Tailored CV").strip()
        contact = (data.get("CONTACT") or "").strip()

        # Header
        doc.add_heading(name, level=0)
        if contact:
            doc.add_paragraph(contact)

        sections = data.get("sections", [])
        for section in sections:
            title = str(section.get("title", "Section")).strip()
            stype = section.get("type", "list")
            content = section.get("content", [])

            if not title and not content:
                continue

            doc.add_heading(title, level=1)

            if stype == "paragraph":
                doc.add_paragraph(str(content))
            else:
                # list/skills/etc. -> bullet list
                items = content if isinstance(content, list) else [content]
                for item in items:
                    text = str(item).strip()
                    if text:
                        p = doc.add_paragraph(style="List Bullet")
                        p.add_run(text)

        doc.save(output_path)
        logger.info(f"DOCX saved at: {output_path}")
        return output_path

    def agent1_cv_tailor(self, cv_path, job_description, template_path, output_dir="./"):
        """Agent 1: Complete CV tailoring workflow"""
        cv_text = self.extract_cv_text(cv_path)
        structured_cv = self.tailor_cv_with_openai(cv_text, job_description)

        base_name = os.path.splitext(os.path.basename(cv_path))[0]
        output_docx = os.path.join(output_dir, f"{base_name}_tailored.docx")
        output_file = self.structured_cv_to_docx(structured_cv, output_docx)
        return {
            'output_file': output_file,
            'structured_cv': structured_cv
        }

    # ================== AGENT 2: COVER LETTER ==================
    
    def generate_cover_letter(self, cv_text, job_description):
        """Agent 2: Generate cover letter"""
        prompt = f"""
You are an expert career consultant.
Based on the following tailored CV and job description,
write a **professional, formal, and compelling cover letter**.

Instructions:
- Use a polite greeting (e.g., "Dear Hiring Manager").
- If the job description includes a company name, address the company directly (e.g., "I am excited to apply to [Company Name]").
- If no company name is mentioned, instead express interest in the position (e.g., "I am excited to apply for this Data Scientist position").
- Highlight skills and experiences from the CV that are most relevant to the job description.
- Keep it concise: 3–4 paragraphs, maximum 1 page.
- End with a polite closing (e.g., "Sincerely, [Your Name], [Email Address], [Contact Number]).

CV:
{cv_text}

Job Description:
{job_description}

Return only the final cover letter text.
"""
        return self.ask_openai(prompt)

    def agent2_cover_letter(self, cv_path, job_description):
        """Agent 2: Generate cover letter from CV"""
        cv_text = self.extract_cv_text(cv_path)
        cover_letter = self.generate_cover_letter(cv_text, job_description)
        return cover_letter

    # ================== AGENT 3: JOB SCRAPING ==================
    
    def clean_text(self, text):
        """Clean and normalize text"""
        if not text:
            return ""
        text = re.sub(r'\s+', ' ', text.strip())
        return text

    def is_relevant(self, text, query):
        """Check if job matches the query using fuzzy matching"""
        if not text:
            return False
        score = fuzz.partial_ratio(query.lower(), text.lower())
        return score >= 60

    def random_delay(self, min_sec=1, max_sec=3):
        """Add random delay to avoid detection"""
        time.sleep(random.uniform(min_sec, max_sec))

    def scrape_newspaper_jobs(self, newspaper_name, newspaper_info, query):
        """Scrape jobs from newspaper sites"""
        jobs = []
        try:
            logger.info(f"Scraping jobs from {newspaper_name}...")
            response = self.session.get(newspaper_info['jobs_url'], timeout=15)
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')
                jobs.extend(self.extract_jobs_from_page(soup, newspaper_info, newspaper_name, query))
            return jobs
        except Exception as e:
            logger.error(f"Error scraping {newspaper_name}: {str(e)}")
            return []

    def extract_jobs_from_page(self, soup, newspaper_info, newspaper_name, query):
        """Extract job listings from a newspaper page"""
        jobs = []
        job_links = soup.select(newspaper_info['selectors']['job_links'])
        for link in job_links[:20]:
            href = link.get('href', '')
            title = link.get_text(strip=True)
            if href and title and self.is_relevant(title, query):
                if not href.startswith('http'):
                    href = urljoin(newspaper_info['base_url'], href)
                job = {
                    'title': self.clean_text(title),
                    'link': href,
                    'newspaper': newspaper_name,
                    'source': newspaper_name,
                    'company': 'Not specified',
                    'location': 'Pakistan',
                    'scraped_at': datetime.now().isoformat()
                }
                jobs.append(job)
        return jobs

    def scrape_linkedin(self, query, location="Pakistan"):
        """Scrape LinkedIn jobs"""
        print("Scraping LinkedIn (past month only)...")
        jobs = []
        try:
            query_encoded = urllib.parse.quote(query)
            loc_encoded = urllib.parse.quote(location)
            url = f"https://www.linkedin.com/jobs/search/?keywords={query_encoded}&location={loc_encoded}&f_TPR=r2592000"

            self.driver.get(url)
            self.random_delay(2, 4)

            job_cards = WebDriverWait(self.driver, 10).until(
                EC.presence_of_all_elements_located((By.CSS_SELECTOR, "div.base-card"))
            )

            for card in job_cards[:20]:
                try:
                    title = card.find_element(By.CSS_SELECTOR, "h3").text.strip()
                    company = card.find_element(By.CSS_SELECTOR, "h4").text.strip()
                    link = card.find_element(By.CSS_SELECTOR, "a").get_attribute("href")

                    try:
                        location_element = card.find_element(By.CSS_SELECTOR, "span.job-search-card__location")
                        job_location = location_element.text.strip()
                    except:
                        job_location = location

                    if self.is_relevant(title, query):
                        jobs.append({
                            "title": title,
                            "company": company,
                            "location": job_location,
                            "link": link,
                            "source": "LinkedIn",
                            "scraped_at": datetime.now().isoformat()
                        })
                except Exception:
                    continue

            return jobs

        except Exception as e:
            logger.error(f"LinkedIn scraping failed: {e}")
            return []

    def scrape_bayt(self, query, location="Pakistan"):
        """Scrape Bayt.com jobs"""
        print("Scraping Bayt.com (past month only)...")
        jobs = []
        try:
            query_encoded = urllib.parse.quote(query)
            url = f"https://www.bayt.com/en/pakistan/jobs/{query_encoded}-jobs/?postedWithin=30"

            self.driver.get(url)
            self.random_delay(2, 4)

            job_cards = WebDriverWait(self.driver, 10).until(
                EC.presence_of_all_elements_located((By.CSS_SELECTOR, "li.has-pointer-d"))
            )

            for card in job_cards[:20]:
                try:
                    title_element = card.find_element(By.CSS_SELECTOR, "h2 a")
                    title = title_element.text.strip()
                    link = title_element.get_attribute("href")
                    if not link.startswith('http'):
                        link = "https://www.bayt.com" + link

                    try:
                        company_element = card.find_element(By.CSS_SELECTOR, "b.m0")
                        company = company_element.text.strip()
                    except:
                        company = "Not specified"

                    try:
                        location_elements = card.find_elements(By.CSS_SELECTOR, "span.color-mid")
                        job_location = location_elements[0].text.strip() if location_elements else location
                    except:
                        job_location = location

                    if self.is_relevant(title, query):
                        jobs.append({
                            "title": title,
                            "company": company,
                            "location": job_location,
                            "link": link,
                            "source": "Bayt.com",
                            "scraped_at": datetime.now().isoformat()
                        })
                except Exception:
                    continue

            return jobs

        except Exception as e:
            logger.error(f"Bayt.com scraping failed: {e}")
            return []

    def scrape_mustakbil(self, query, location="Pakistan"):
        """Scrape Mustakbil.com jobs"""
        print("Scraping Mustakbil.com (past month only)...")
        jobs = []
        try:
            query_encoded = urllib.parse.quote(query)
            url = f"https://mustakbil.com/jobs/search?q={query_encoded}&location=pakistan&posted_within=30"

            self.driver.get(url)
            self.random_delay(2, 4)

            job_cards = None
            selectors_to_try = [
                "div.job-item",
                "div.job-card", 
                "div.listing",
                "article.job",
                "div.search-result"
            ]

            for selector in selectors_to_try:
                try:
                    job_cards = WebDriverWait(self.driver, 8).until(
                        EC.presence_of_all_elements_located((By.CSS_SELECTOR, selector))
                    )
                    if job_cards:
                        break
                except:
                    continue

            if not job_cards:
                job_cards = self.driver.find_elements(By.CSS_SELECTOR, "div")
                job_cards = [card for card in job_cards if card.text and len(card.text.strip()) > 20]

            for card in job_cards[:20]:
                try:
                    title = ""
                    company = ""
                    link = ""

                    try:
                        title_element = card.find_element(By.CSS_SELECTOR, "h3 a")
                        title = title_element.text.strip()
                        link = title_element.get_attribute("href")
                    except:
                        try:
                            title_element = card.find_element(By.CSS_SELECTOR, "a[href*='job']")
                            title = title_element.text.strip()
                            link = title_element.get_attribute("href")
                        except:
                            links = card.find_elements(By.TAG_NAME, "a")
                            for link_elem in links:
                                href = link_elem.get_attribute("href") or ""
                                text = link_elem.text.strip()
                                if ("job" in href.lower() or "career" in href.lower()) and len(text) > 10:
                                    title = text
                                    link = href
                                    break

                    if not title or not link:
                        continue

                    try:
                        company_selectors = ["span.company", "div.company", "p.company", ".employer"]
                        for selector in company_selectors:
                            try:
                                company_element = card.find_element(By.CSS_SELECTOR, selector)
                                company = company_element.text.strip()
                                break
                            except:
                                continue
                        if not company:
                            company = "Not specified"
                    except:
                        company = "Not specified"

                    if link and not link.startswith('http'):
                        link = "https://mustakbil.com" + link

                    if title and link and self.is_relevant(title, query):
                        jobs.append({
                            "title": title,
                            "company": company,
                            "location": location,
                            "link": link,
                            "source": "Mustakbil.com",
                            "scraped_at": datetime.now().isoformat()
                        })

                except Exception:
                    continue

            return jobs

        except Exception as e:
            logger.error(f"Mustakbil.com scraping failed: {e}")
            return []

    def agent3_job_scraper(self, user_query, location="Pakistan"):
        """Agent 3: Comprehensive job scraping"""
        print(f"Starting job search for '{user_query}' in {location}")
        all_jobs = []

        # Scrape newspaper sites
        for newspaper_name, newspaper_info in self.newspapers.items():
            jobs = self.scrape_newspaper_jobs(newspaper_name, newspaper_info, user_query)
            all_jobs.extend(jobs)
            time.sleep(2)

        # Scrape job platforms
        platforms = [
            ("LinkedIn", lambda: self.scrape_linkedin(user_query, location)),
            ("Bayt.com", lambda: self.scrape_bayt(user_query, location)),
            ("Mustakbil.com", lambda: self.scrape_mustakbil(user_query, location))
        ]

        for site_name, scrape_func in platforms:
            try:
                jobs = scrape_func()
                all_jobs.extend(jobs)
                self.random_delay(3, 5)
            except Exception as e:
                logger.error(f"{site_name} completely failed: {e}")
                continue

        return all_jobs

    # ================== AGENT 4: STRENGTHS/WEAKNESSES ==================
    
    def analyze_strengths_weaknesses(self, cv_text, job_description):
        """Agent 4: Analyze CV strengths and weaknesses"""
        prompt = f"""
Analyze this CV for the job position described in this job description.
Return **only very short bullet points**.

1. Strengths
2. Weaknesses  
3. Market comparison (skills/experience gaps)

Format:
Strengths:
- ...
Weaknesses:
- ...
Market:
- ...

CV:
{cv_text}

Job Description:
{job_description}
"""
        return self.ask_openai(prompt)

    def agent4_strengths_weaknesses(self, cv_path, job_description):
        """Agent 4: Complete strengths/weaknesses analysis"""
        cv_text = self.extract_cv_text(cv_path)
        analysis = self.analyze_strengths_weaknesses(cv_text, job_description)
        return analysis

    # ================== AGENT 5: COURSE SUGGESTIONS ==================
    
    def get_course_names_from_openai(self, cv_text, job_description):
        """Get course suggestions from OpenAI"""
        prompt = f"""
You are an expert career coach.
Based on the following CV and job description, suggest 5-7 relevant courses
that help improve skills and close gaps.

Instructions:
- Return only course names, one per line.
- Keep it short and clear.

CV:
{cv_text}

Job Description:
{job_description}
"""
        response = self.ask_openai(prompt)
        course_names = [line.strip() for line in response.splitlines() if line.strip()]
        return course_names

    def get_coursera_link(self, course_name):
        """Get Coursera link for a course"""
        query = quote(course_name)
        search_url = f"https://www.coursera.org/search?query={query}"
        headers = {"User-Agent": "Mozilla/5.0"}
        
        try:
            response = requests.get(search_url, headers=headers, timeout=10)
            soup = BeautifulSoup(response.text, "html.parser")
            a_tag = soup.select_one("a[data-click-key='search.search.click.search_card']")
            if a_tag and a_tag.get("href"):
                href = a_tag["href"]
                if href.startswith("/learn/") or href.startswith("/specializations/"):
                    return f"https://www.coursera.org{href}"
        except:
            pass
        return "Link not found"

    def agent5_course_suggestions_with_links(self, cv_path, job_description):
        """Agent 5: Generate course suggestions with Coursera links"""
        cv_text = self.extract_cv_text(cv_path)
        course_names = self.get_course_names_from_openai(cv_text, job_description)
        
        course_list = []
        for course in course_names:
            link = self.get_coursera_link(course)
            course_list.append(f"- {course} : {link}")
        
        return "\n".join(course_list)

    # ================== AGENT 6: WEEKLY LEARNING PLAN ==================
    
    def get_weekly_learning_plan(self, cv_text, job_description):
        """Agent 6: Generate weekly learning plan"""
        prompt = f"""
You are an expert career and learning coach.
Based on this CV and the job description, do the following:

1. Identify **one key skill** to focus on for the job.
2. Create a **1-week learning plan**, broken down by day, including:
   - Daily learning hours
   - Exercises or practical tasks

Instructions:
- Keep it short and actionable.
- Use bullet points for clarity.
- Each day should include 1-2 exercises or practical tasks.
- Example format:

Skill to focus: <Skill Name>
Weekly Plan:
- Day 1 (3 hrs): Task 1, Task 2
- Day 2 (3 hrs): Task 1, Task 2
...

CV:
{cv_text}

Job Description:
{job_description}
"""
        return self.ask_openai(prompt)

    def agent6_weekly_learning_scheduler(self, cv_path, job_description):
        """Agent 6: Generate weekly learning schedule"""
        cv_text = self.extract_cv_text(cv_path)
        weekly_plan = self.get_weekly_learning_plan(cv_text, job_description)
        return weekly_plan

    # ================== AGENT 7: CAREER ROADMAP ==================
    
    def get_career_roadmap_from_description(self, job_description, years=3):
        """Agent 7: Generate career roadmap from job description"""
        prompt = f"""
You are an expert career mentor.
Based on the following job description, create a **long-term career roadmap**.

Instructions:
- Suggest a **1-{years} year plan** for career growth.
- Guess the next steps in the career automatically (e.g., Junior → Mid → Senior).
- For each step, list:
    - Key skills to acquire
    - Suggested courses/projects (short list)
    - Milestones/timeline
- Keep it bullet-pointed, clear, and actionable.
- Output format:

Step 1: <Role/Title> (<Timeline>)
- Skills: ...
- Courses/Projects: ...
- Milestones: ...

Return only the roadmap in bullet points.

Job Description:
{job_description}
"""
        return self.ask_openai(prompt)

    def agent7_career_path_planner(self, job_description, years=3):
        """Agent 7: Generate career roadmap from job description"""
        roadmap = self.get_career_roadmap_from_description(job_description, years)
        return roadmap

    # ================== UTILITY METHODS ==================
    
    def save_jobs_to_file(self, jobs, user_query, location, filename=None):
        """Save job search results to JSON file"""
        if not filename:
            safe_query = "".join(c for c in user_query if c.isalnum() or c in (' ', '-', '_')).strip()
            safe_query = safe_query.replace(' ', '_')
            filename = f"jobs_{safe_query}_{len(jobs)}.json"

        results = {
            "search_query": user_query,
            "location": location,
            "total_jobs": len(jobs),
            "scraped_at": datetime.now().isoformat(),
            "sites_scraped": list(self.newspapers.keys()) + ["LinkedIn", "Bayt.com", "Mustakbil.com"],
            "date_filter": "Past month only for platforms",
            "jobs": jobs
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        logger.info(f"Results saved to: {filename}")
        return filename

    def display_job_summary(self, jobs, user_query, location):
        """Display summary of scraped jobs"""
        print("\n" + "=" * 60)
        print("SCRAPING SUMMARY")
        print("=" * 60)

        sources = {}
        for job in jobs:
            source = job['source']
            sources[source] = sources.get(source, 0) + 1

        total_jobs = len(jobs)
        print(f"Total Jobs Found: {total_jobs}")
        print("\nBreakdown by source:")
        for source, count in sources.items():
            print(f"  • {source}: {count} jobs")

        print(f"\nSearch Query: '{user_query}'")
        print(f"Location: {location}")
        print("Filter: Past month only for platforms")

        if total_jobs > 0:
            print(f"\nSample jobs found:")
            for i, job in enumerate(jobs[:8], 1):
                print(f"  {i:2d}. {job['title'][:50]:<50} | {job['source']:<15}")
                print(f"      Company: {job['company'][:40]}")
                print()
        else:
            print("\nNo jobs found. Try different keywords.")

    def close(self):
        """Close browser and cleanup"""
        if hasattr(self, 'driver') and self.driver:
            self.driver.quit()

    # ================== COMPLETE WORKFLOW ==================
    
    def extract_job_title_from_description(self, job_description):
        """Extract job title from job description using OpenAI"""
        prompt = f"""
Extract the exact job title from this job description. Return only the job title, nothing else.

Job Description:
{job_description}

Examples:
- If description mentions "Software Engineer position", return "Software Engineer"
- If description mentions "Marketing Manager role", return "Marketing Manager"
- If description mentions "Data Scientist opening", return "Data Scientist"

Return only the job title:
"""
        job_title = self.ask_openai(prompt)
        return job_title.strip() if job_title else "Software Engineer"

    def complete_career_workflow(self, cv_path, job_description, template_path=None, 
                                output_dir="./", location="Pakistan"):
        """
        Complete career automation workflow:
        1. Tailor CV
        2. Generate cover letter
        3. Scrape jobs
        4. Analyze strengths/weaknesses
        5. Suggest courses with links
        6. Create weekly learning plan
        7. Generate career roadmap
        """
        results = {}
        
        try:
            print("=" * 60)
            print("CAREER AUTOMATION SYSTEM - COMPLETE WORKFLOW")
            print("=" * 60)
            
            # Extract original CV text
            cv_text = self.extract_cv_text(cv_path)
            
            # Extract job title from description
            target_job_title = self.extract_job_title_from_description(job_description)
            print(f"Extracted job title from description: '{target_job_title}'")
            
            # AGENT 1: CV Tailoring
            if template_path:
                print("\n1. Tailoring CV...")
                tailored_cv_path, structured_cv = self.agent1_cv_tailor(
                    cv_path, job_description, template_path, output_dir
                )
                results['tailored_cv_path'] = tailored_cv_path
                results['structured_cv'] = structured_cv
                print(f"   ✓ Tailored CV saved: {tailored_cv_path}")
            else:
                print("\n1. Skipping CV tailoring (no template provided)")
                tailored_cv_path = cv_path
            
            # AGENT 2: Cover Letter
            print("\n2. Generating cover letter...")
            cover_letter = self.agent2_cover_letter(tailored_cv_path, job_description)
            results['cover_letter'] = cover_letter
            print("   ✓ Cover letter generated")
            
            # AGENT 3: Job Scraping
            print(f"\n3. Scraping jobs for '{target_job_title}'...")
            jobs = self.agent3_job_scraper(target_job_title, location)
            results['jobs'] = jobs
            results['job_summary'] = {
                'total_jobs': len(jobs),
                'sources': list(set([job['source'] for job in jobs]))
            }
            print(f"   ✓ Found {len(jobs)} relevant jobs")
            
            # Save jobs to file
            job_file = self.save_jobs_to_file(jobs, target_job_title, location)
            results['job_file_path'] = job_file
            
            # AGENT 4: Strengths/Weaknesses Analysis
            print(f"\n4. Analyzing strengths/weaknesses...")
            strengths_analysis = self.agent4_strengths_weaknesses(cv_path, job_description)
            results['strengths_weaknesses'] = strengths_analysis
            print("   ✓ Analysis completed")
            
            # AGENT 5: Course Suggestions
            print(f"\n5. Finding relevant courses...")
            course_suggestions = self.agent5_course_suggestions_with_links(cv_path, job_description)
            results['course_suggestions'] = course_suggestions
            print("   ✓ Course suggestions with links generated")
            
            # AGENT 6: Weekly Learning Plan
            print(f"\n6. Creating weekly learning plan...")
            weekly_plan = self.agent6_weekly_learning_scheduler(cv_path, job_description)
            results['weekly_learning_plan'] = weekly_plan
            print("   ✓ Weekly learning plan created")
            
            # AGENT 7: Career Roadmap
            print(f"\n7. Generating career roadmap...")
            career_roadmap = self.agent7_career_path_planner(job_description, years=3)
            results['career_roadmap'] = career_roadmap
            print("   ✓ Career roadmap generated")
            
            print("\n" + "=" * 60)
            print("WORKFLOW COMPLETED SUCCESSFULLY")
            print("=" * 60)
            
            return results
            
        except Exception as e:
            logger.error(f"Workflow error: {e}")
            return results
        finally:
            self.close()

    def display_complete_results(self, results):
        """Display all results in a formatted way"""
        print("\n" + "=" * 80)
        print("COMPLETE CAREER AUTOMATION RESULTS")
        print("=" * 80)
        
        # Cover Letter
        if 'cover_letter' in results:
            print("\n📝 COVER LETTER:")
            print("-" * 40)
            print(results['cover_letter'])
        
        # Jobs Summary
        if 'jobs' in results:
            print(f"\n💼 JOBS FOUND: {len(results['jobs'])}")
            print("-" * 40)
            for i, job in enumerate(results['jobs'][:5], 1):
                print(f"{i}. {job['title']}")
                print(f"   Company: {job['company']}")
                print(f"   Source: {job['source']}")
                print(f"   Link: {job['link']}")
                print()
        
        # Strengths/Weaknesses
        if 'strengths_weaknesses' in results:
            print("\n📊 STRENGTHS & WEAKNESSES ANALYSIS:")
            print("-" * 40)
            print(results['strengths_weaknesses'])
        
        # Course Suggestions
        if 'course_suggestions' in results:
            print("\n📚 RECOMMENDED COURSES:")
            print("-" * 40)
            print(results['course_suggestions'])
        
        # Weekly Learning Plan
        if 'weekly_learning_plan' in results:
            print("\n📅 WEEKLY LEARNING PLAN:")
            print("-" * 40)
            print(results['weekly_learning_plan'])
        
        # Career Roadmap
        if 'career_roadmap' in results:
            print("\n🚀 CAREER ROADMAP:")
            print("-" * 40)
            print(results['career_roadmap'])


# ================== STANDALONE AGENT FUNCTIONS ==================

def run_agent1_only(api_key, cv_path, job_description, template_path, output_dir="./"):
    """Run only Agent 1: CV Tailoring"""
    system = CareerAutomationSystem(api_key)
    try:
        return system.agent1_cv_tailor(cv_path, job_description, template_path, output_dir)
    finally:
        system.close()

def run_agent2_only(api_key, cv_path, job_description):
    """Run only Agent 2: Cover Letter Generation"""
    system = CareerAutomationSystem(api_key)
    try:
        return system.agent2_cover_letter(cv_path, job_description)
    finally:
        system.close()

def run_agent3_only(api_key, job_description, location="Pakistan"):
    """Run only Agent 3: Job Scraping"""
    system = CareerAutomationSystem(api_key)
    try:
        # Extract job title from description
        job_title = system.extract_job_title_from_description(job_description)
        jobs = system.agent3_job_scraper(job_title, location)
        system.display_job_summary(jobs, job_title, location)
        return jobs
    finally:
        system.close()

def run_agent4_only(api_key, cv_path, job_description):
    """Run only Agent 4: Strengths/Weaknesses Analysis"""
    system = CareerAutomationSystem(api_key)
    try:
        return system.agent4_strengths_weaknesses(cv_path, job_description)
    finally:
        system.close()

def run_agent5_only(api_key, cv_path, job_description):
    """Run only Agent 5: Course Suggestions"""
    system = CareerAutomationSystem(api_key)
    try:
        return system.agent5_course_suggestions_with_links(cv_path, job_description)
    finally:
        system.close()

def run_agent6_only(api_key, cv_path, job_description):
    """Run only Agent 6: Weekly Learning Plan"""
    system = CareerAutomationSystem(api_key)
    try:
        return system.agent6_weekly_learning_scheduler(cv_path, job_description)
    finally:
        system.close()

def run_agent7_only(api_key, job_description, years=3):
    """Run only Agent 7: Career Roadmap"""
    system = CareerAutomationSystem(api_key)
    try:
        return system.agent7_career_path_planner(job_description, years)
    finally:
        system.close()


# ================== MAIN EXECUTION ==================

def main():
    """Main execution function with user interaction"""
    print("🎯 CAREER AUTOMATION SYSTEM")
    print("Integrates CV tailoring, job search, and career planning")
    print("=" * 65)
    
    # Configuration - read OpenAI API key from environment
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("❌ API key is required!")
        return
    
    # User inputs
    cv_path = input("📄 Enter CV file path (PDF/DOCX): ").strip()
    if not os.path.exists(cv_path):
        print("❌ CV file not found!")
        return
    
    job_description = input("📋 Enter job description or paste job posting: ").strip()
    if not job_description:
        print("❌ Job description cannot be empty!")
        return
    
    location = input("📍 Enter location [default: Pakistan]: ").strip() or "Pakistan"
    template_path = input("🎨 Enter CV template path (optional, for PDF generation): ").strip()
    
    # Choose workflow
    print("\nChoose workflow:")
    print("1. Complete workflow (all agents)")
    print("2. Individual agent")
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "1":
        # Complete workflow
        system = CareerAutomationSystem(api_key)
        results = system.complete_career_workflow(
            cv_path=cv_path,
            job_description=job_description,
            template_path=template_path if template_path else None,
            location=location
        )
        system.display_complete_results(results)
        
    elif choice == "2":
        # Individual agent selection
        print("\nSelect agent:")
        print("1. CV Tailoring")
        print("2. Cover Letter")
        print("3. Job Scraping")
        print("4. Strengths/Weaknesses")
        print("5. Course Suggestions")
        print("6. Weekly Learning Plan")
        print("7. Career Roadmap")
        
        agent_choice = input("Enter agent number (1-7): ").strip()
        
        if agent_choice == "1":
            if not template_path:
                template_path = input("🎨 CV template path required for Agent 1: ").strip()
            result = run_agent1_only(api_key, cv_path, job_description, template_path)
            print(f"\n✓ Tailored CV saved: {result['output_file']}")
            
        elif agent_choice == "2":
            result = run_agent2_only(api_key, cv_path, job_description)
            print("\n📝 COVER LETTER:")
            print("-" * 40)
            print(result)
            
        elif agent_choice == "3":
            result = run_agent3_only(api_key, job_description, location)
            
        elif agent_choice == "4":
            result = run_agent4_only(api_key, cv_path, job_description)
            print("\n📊 STRENGTHS & WEAKNESSES:")
            print("-" * 40)
            print(result)
            
        elif agent_choice == "5":
            result = run_agent5_only(api_key, cv_path, job_description)
            print("\n📚 COURSE SUGGESTIONS:")
            print("-" * 40)
            print(result)
            
        elif agent_choice == "6":
            result = run_agent6_only(api_key, cv_path, job_description)
            print("\n📅 WEEKLY LEARNING PLAN:")
            print("-" * 40)
            print(result)
            
        elif agent_choice == "7":
            years = int(input("📈 Enter roadmap duration in years [default: 3]: ").strip() or "3")
            result = run_agent7_only(api_key, job_description, years)
            print("\n🚀 CAREER ROADMAP:")
            print("-" * 40)
            print(result)
            
        else:
            print("❌ Invalid agent selection!")
    
    else:
        print("❌ Invalid choice!")

if __name__ == "__main__":
    main()
