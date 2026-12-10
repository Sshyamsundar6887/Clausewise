# ClauseWise — AI-Powered Legal Document Analyzer

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Interface: Gradio](https://img.shields.io/badge/Interface-Gradio-orange)](https://gradio.app/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](Dockerfile)

**ClauseWise** is an open-source, AI-powered legal document analyzer that simplifies, decodes, and classifies complex legal contracts and agreements. Built with Python, Hugging Face Transformers, spaCy, and Gradio, it helps individuals, startups, and legal teams understand dense legal text without relying on proprietary SaaS tools.

---

## Key Features

- **Clause Simplification**: Rewrites complex legal clauses into clear, plain-English explanations while preserving key legal meaning (with built-in fallback demo mode when running without external model access).
- **Named Entity Recognition (NER)**: Extracts key entities such as parties, organizations, dates, monetary values, obligations, and locations using spaCy and NLP pipelines.
- **Clause Extraction & Categorization**: Segments documents into individual clauses, categorizes them (e.g., Confidentiality, Payment, Termination, Liability), and assesses clause importance.
- **Document Classification**: Automatically classifies legal documents (e.g., Non-Disclosure Agreements, Employment Contracts, Service Agreements, Lease Agreements).
- **Executive Summary & Risk Assessment**: Generates a structured overview of obligations, document type, and overall risk level.
- **Multi-Format Document Ingestion**: Supports `.pdf`, `.docx`, and `.txt` files via PyMuPDF, `pypdf`, `python-docx`, and `docx2txt`.
- **Interactive Web UI**: Includes a ready-to-run Gradio interface (`http://localhost:7860`) for uploading and analyzing documents interactively.

---

## Tech Stack

- **Language**: Python 3.9+
- **ML & NLP**: PyTorch, Hugging Face `transformers`, `accelerate`, `spacy` (`en_core_web_sm`), `nltk`, `scikit-learn`, `textblob`
- **Document Parsing**: `PyMuPDF`, `pypdf`, `python-docx`, `docx2txt`, `pdf2docx`
- **Web & API**: `gradio`, `fastapi`, `uvicorn`, `streamlit`
- **Containerization & Deployment**: Docker, Docker Compose, `Procfile`

---

## Repository Structure

```text
Clausewise/
├── clausewise_implementation.py   # Core analyzer (ClauseWiseAnalyzer) & Gradio UI
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Container image definition (exposes port 7860)
├── docker-compose.yml             # Multi-container/service orchestration
├── Procfile & runtime.txt         # Platform deployment configuration
├── config/                        # Configuration files
├── docs/                          # Project documentation
├── sample_documents/              # Sample legal documents for testing
├── tests/                         # Test suite
├── uploads/                       # Upload working directory
└── LICENSE                        # MIT License
```

---

## Setup & Installation

### Option 1: Local Python Environment

1. **Clone the repository**
   ```bash
   git clone https://github.com/Sshyamsundar6887/Clausewise.git
   cd Clausewise
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies and spaCy model**
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

4. **Configure environment variables (optional)**
   If using gated Hugging Face models, create a `.env` file with your token:
   ```env
   HUGGINGFACE_TOKEN=your_token_here
   ```

5. **Run the application**
   ```bash
   python clausewise_implementation.py
   ```
   Open your browser to `http://localhost:7860`.

### Option 2: Docker

```bash
docker build -t clausewise .
docker run -p 7860:7860 clausewise
```

Or using Docker Compose:

```bash
docker-compose up --build
```

---

## Usage

### Web Interface
1. Start the Gradio server (`python clausewise_implementation.py` or via Docker).
2. Navigate to `http://localhost:7860`.
3. Upload a legal document (`.pdf`, `.docx`, or `.txt`)—or test with a file from `sample_documents/`.
4. Review the extracted clauses, plain-language simplifications, named entities, document classification, obligations, and risk summary.

### Python API
You can also invoke `ClauseWiseAnalyzer` directly in Python:

```python
from clausewise_implementation import ClauseWiseAnalyzer

analyzer = ClauseWiseAnalyzer()
results = analyzer.analyze_document("sample_documents/sample_contract.pdf")
print(results)
```

---

## Contributing & Issues

Contributions, bug reports, and feature suggestions are welcome! Please open an issue or pull request in the [GitHub Issues](https://github.com/Sshyamsundar6887/Clausewise/issues) tracker.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
