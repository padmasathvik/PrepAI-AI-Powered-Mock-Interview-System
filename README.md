## &#x20;

## Project Structure

```text
PrepAI/
│
├── app.py
├── config.py
│
├── modules/
│   ├── llm_engine.py
│   ├── speech_engine.py
│   ├── video_engine.py
│   └── bert_engine.py
│
├── templates/
│   └── index.html
│
├── static/
│
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd PrepAI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

Install the dependencies specified in your project's requirements file.

### 4. Run the Application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

## Future Enhancements

- Candidate authentication and interview history.
- Personalized interview preparation paths.
- Support for additional interview categories.
- Advanced real-time feedback and analytics.
- Cloud-based deployment and scalability.

## Author

**Sharath Chandra**
