# Resume Screening and Ranking System

## Overview

The Resume Screening and Ranking System is an AI-powered recruitment solution designed to automate resume screening and candidate ranking. The system processes a collection of resumes, identifies suitable candidates based on predefined criteria, and ranks shortlisted candidates according to their relevance and qualifications.

This helps recruiters streamline the hiring process, reduce manual effort, and improve candidate selection efficiency.

---

## Features

* Automated resume classification
* Candidate shortlisting based on job requirements
* Resume ranking and scoring
* Batch processing of multiple resumes
* Modular and extensible architecture
* Support for AI/ML-based candidate evaluation

---

## Project Structure

```text
project-root/
│
├── data/
│   └── resumes/
│       ├── candidate_1.pdf
│       ├── candidate_2.pdf
│       └── ...
│
├── src/
│   ├── core/
│   │   └── ML/
│   │       ├── resume_classifier.py
│   │       ├── resume_sorter.py
│   │       └── ...
│   │
│   └── main.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Workflow

1. Load resumes from the configured directory.
2. Classify resumes based on predefined criteria.
3. Shortlist suitable candidates.
4. Rank shortlisted candidates based on resume content.
5. Generate a sorted list of candidates.

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/your-org/resume-screening-system.git
cd resume-screening-system
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate the Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Example

```python
from src.core.ML.resume_classifier import classify_resume
from src.core.ML.resume_sorter import sort_resumes

data_path = '../data/resumes'

resumes_shortlisted = classify_resume(data_path)

sorted_resumes = sort_resumes(
    data_path,
    resumes_shortlisted
)

print(
    'The resumes are sorted based on the '
    'information mentioned in the resumes.'
)
```

### Run the Application

```bash
python src/main.py
```

---

## Core Components

### Resume Classifier

The classifier module:

* Reads resumes from the specified directory
* Extracts and analyzes resume content
* Identifies suitable candidates
* Produces a shortlist of resumes

```python
resumes_shortlisted = classify_resume(data_path)
```

### Resume Sorter

The sorter module:

* Evaluates shortlisted resumes
* Assigns ranking scores
* Sorts candidates based on relevance

```python
sorted_resumes = sort_resumes(
    data_path,
    resumes_shortlisted
)
```

---

## Example Output

```text
Shortlisted Candidates
----------------------
1. Candidate_A.pdf
2. Candidate_B.pdf
3. Candidate_C.pdf

Ranked Candidates
-----------------
1. Candidate_B.pdf  Score: 95
2. Candidate_A.pdf  Score: 91
3. Candidate_C.pdf  Score: 85
```

---

## Configuration

The following parameters can be customized:

| Parameter            | Description                           |
| -------------------- | ------------------------------------- |
| Resume Directory     | Input location containing resumes     |
| Classification Rules | Criteria used for shortlisting        |
| Ranking Logic        | Candidate scoring mechanism           |
| Keywords             | Skills and technologies to prioritize |

---

## Supported Formats

Depending on implementation:

* PDF
* DOCX
* TXT

---

## Future Enhancements

* Job Description Matching
* LLM-Based Resume Evaluation
* Candidate Fit Scoring
* Skill Gap Analysis
* Explainable Ranking Reports
* ATS Integration
* Semantic Search using Vector Databases
* Recruiter Dashboard

---

## Benefits

* Faster resume screening
* Consistent candidate evaluation
* Reduced recruiter workload
* Improved hiring efficiency
* Scalable recruitment process

---

## Contributing

1. Fork the repository
2. Create a feature branch

```bash
git checkout -b feature/new-feature
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push to your branch

```bash
git push origin feature/new-feature
```

5. Create a Pull Request

---

## License

This project is licensed under the MIT License.

## API

The new `/rank` endpoint provides resume ranking functionality.

- **URL**: `/rank`
- **Method**: POST
- **Content-Type**: `multipart/form-data`
- **Parameters**:
  - `job_id` (string) – identifier of the job description (e.g., `computer_vision`).
  - `resumes` – one or more uploaded files (PDF or DOCX).
- **Responses**:
  - `200 OK` – JSON array `[{"filename": "<file>", "score": <0-100>}, ...]` sorted descending.
  - `400 Bad Request` – missing/invalid inputs.
  - `500 Internal Server Error` – unexpected processing errors.

## Streamlit UI

Run the UI with:

```bash
streamlit run ui/rank_app.py
```

The UI allows users to:

- Select a job description from a dropdown.
- Upload multiple resumes (PDF/DOCX).
- Submit the request to the `/rank` endpoint.
- View the ranking results in a table.

Make sure the FastAPI server is running (e.g., `uvicorn src.api.app:app --reload`) before using the UI.
