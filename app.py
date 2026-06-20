from flask import Flask, render_template, request, send_file
import os
import re
import PyPDF2
import spacy
import gdown

from sklearn.metrics.pairwise import cosine_similarity

from sentence_transformers import SentenceTransformer

from reportlab.pdfgen import canvas

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

nlp = spacy.load("en_core_web_sm")

sbert_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

report_data = {}

RESUME_FOLDER = "resume"
DRIVE_FOLDER = "drive_resumes"

def extract_skill_experience(text, skills):

    experience_data = {}

    text_lower = text.lower()

    for skill in skills:

        pattern = (
            skill.lower()
            + r'.{0,50}?(\d+)'
            + r'\s*\+?\s*years?'
        )

        match = re.search(
            pattern,
            text_lower
        )

        if match:

            experience_data[skill] = int(
                match.group(1)
            )

        else:

            experience_data[skill] = 0

    return experience_data


def extract_text(pdf_path):

    text = ""

    with open(pdf_path, "rb") as file:

        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:

            content = page.extract_text()

            if content:
                text += content

    return text


@app.route("/", methods=["GET", "POST"])
def home():

    global report_data

    if request.method == "POST":

        drive_link = request.form.get(
            "drive_link",
            ""
        )

        print("Drive Link:", drive_link)

        if drive_link:

            download_drive_resumes()

        global all_resumes

        all_resumes = load_resumes()

        print(
            "Loaded",
            len(all_resumes),
            "resumes"
        )

        job_description = request.form.get(
            "job_description",
            ""
        )

        shortlist_percent = int(
            request.form.get(
                "shortlist_percent",
                30
            )
        )
        skills_list = [
            "Python","Java","C++","C","R",
            "Flask","Django","React","Angular","NodeJS",
            "HTML","CSS","JavaScript","TypeScript",
            "SQL","MySQL","PostgreSQL","MongoDB",
            "Machine Learning","Deep Learning","NLP",
            "TensorFlow","PyTorch","Scikit-Learn",
            "Git","GitHub",
            "AWS","Azure","GCP",
            "Docker","Kubernetes",
            "REST APIs","FastAPI",
            "Power BI","Tableau",
            "Generative AI","LLM","LangChain"
        ]

        ranked_candidates = []

        for resume in all_resumes:

            resume_text = resume["text"]

            found_skills = []

            doc = nlp(resume_text)

            resume_words = []

            for token in doc:

                resume_words.append(
                    token.text.lower()
                )

            for skill in skills_list:

                if skill.lower() in resume_words:

                    found_skills.append(skill)

            job_skills = []

            job_doc = nlp(
                job_description
            )

            job_words = []

            for token in job_doc:

                job_words.append(
                    token.text.lower()
                )

            for skill in skills_list:

                if skill.lower() in job_words:

                    job_skills.append(skill)

            resume_experience = extract_skill_experience(
                resume_text,
                skills_list
            )

            experience_score = 0

            for skill in found_skills:

                experience_score += resume_experience.get(
                    skill,
                    0
                )

            if experience_score > 100:

                experience_score = 100

            resume_embedding = sbert_model.encode(
                resume_text
            )

            job_embedding = sbert_model.encode(
                job_description
            )

            similarity = cosine_similarity(
                [resume_embedding],
                [job_embedding]
            )

            match_score = int(
                similarity[0][0] * 100
            )

            skill_score = int(
                (
                    len(found_skills)
                    /
                    max(len(job_skills), 1)
                ) * 100
            )

            if skill_score > 100:

                skill_score = 100

            score = int(
                (0.6 * match_score)
                +
                (0.2 * skill_score)
                +
                (0.2 * experience_score)
            )

            if score > 100:

                score = 100

            ranked_candidates.append({

                "name": resume["filename"],

                "score": score,

                "skills": found_skills,

                "experience": resume_experience

            })

        ranked_candidates.sort(

            key=lambda x: x["score"],

            reverse=True

        )

        shortlist_count = max(
            1,
            int(
                len(ranked_candidates)
                *
                shortlist_percent
                / 100
            )
        )

        shortlisted_candidates = ranked_candidates[
            :shortlist_count
        ]

        print("\nTOP CANDIDATES\n")

        for candidate in ranked_candidates:

            print(
                candidate["name"],
                "-",
                candidate["score"]
            )

        report_data = {

            "ranking": ranked_candidates

        }

        return render_template(

        "index.html",

        ranking=ranked_candidates,

        shortlisted=shortlisted_candidates

    )

    return render_template(
        "index.html"
    )


@app.route("/download")

def download():

    global report_data

    pdf = canvas.Canvas(
        "report.pdf"
    )

    y = 800

    pdf.setFont(
        "Helvetica-Bold",
        18
    )

    pdf.drawString(
        80,
        y,
        "AI Resume Analysis Report"
    )

    y -= 50

    pdf.setFont(
        "Helvetica",
        12
    )

    pdf.drawString(
        80,
        y,
        f"Resume Score: {report_data['score']}/100"
    )

    y -= 30

    pdf.drawString(
        80,
        y,
        f"Job Match: {report_data['match']}%"
    )

    y -= 40

    pdf.drawString(
        80,
        y,
        "Detected Skills:"
    )

    y -= 30

    for skill in report_data["skills"]:

        pdf.drawString(
            100,
            y,
            "- " + skill
        )

        y -= 20


    y -= 20

    pdf.drawString(
        80,
        y,
        "Missing Skills:"
    )

    y -= 30

    for skill in report_data["missing"]:

        pdf.drawString(
            100,
            y,
            "- " + skill
        )

        y -= 20


    y -= 20

    pdf.drawString(
        80,
        y,
        "Missing Resume Sections:"
    )

    y -= 30

    for item in report_data["sections"]:

        pdf.drawString(
            100,
            y,
            "- " + item
        )

        y -= 20


    y -= 20

    pdf.drawString(
        80,
        y,
        "AI Suggestions:"
    )

    y -= 30

    for item in report_data["feedback"]:

        pdf.drawString(
            100,
            y,
            "- " + item
        )

        y -= 20

    pdf.save()

    return send_file(
        "report.pdf",
        as_attachment=True
    )
def load_resumes(folder_path=RESUME_FOLDER):

    all_resumes = []

    pdf_files = os.listdir(
        folder_path
    )

    for pdf in pdf_files:

        pdf_path = os.path.join(
            folder_path,
            pdf
        )

        text = extract_text(
            pdf_path
        )

        all_resumes.append({

            "filename": pdf,

            "text": text

        })

    return all_resumes

all_resumes = load_resumes()

def download_drive_resumes():

    print("Downloading resumes from Google Drive...")

    os.makedirs(
        DRIVE_FOLDER,
        exist_ok=True
    )

print(
    "Total Resumes:",
    len(all_resumes)
)

for resume in all_resumes:

    print(
        "Found Resume:",
        resume["filename"]
    )
    
if __name__ == "__main__":

    app.run(debug=True)