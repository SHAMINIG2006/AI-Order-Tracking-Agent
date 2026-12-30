# AI Order Tracking Agent with RAG

## Project Overview

An AI-powered customer support ticket triage agent built using Python and Google Gemini API.

The project combines AI agent tool calling and Retrieval-Augmented Generation (RAG) to classify customer support tickets, retrieve relevant policy information, and generate policy-grounded customer replies.

## Key Features

- Automatic ticket classification.
- AI-powered customer reply generation.
- Order information lookup using agent tools.
- Policy document retrieval using RAG.
- Policy source citations.
- Human escalation for uncertain or unsupported policy requests.
- FastAPI REST API integration.
- Input validation and error handling.
- Request logging.
- Automated evaluation using ground-truth tickets.
- Rate-limit-aware evaluation with retry handling.

## Technologies Used

- Python
- Google Gemini API
- Google GenAI SDK
- FastAPI
- Uvicorn
- Retrieval-Augmented Generation (RAG)
- Requests
- JSON
- Unittest

## Project Structure

```text
AI-Order-Tracking-Agent/
│
├── main.py
├── api.py
├── evaluate.py
├── eval_tickets.json
├── tickets.json
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── tests/
│   └── test_api.py
│
├── logs/
│   └── .gitkeep
│
└── policy_docs/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-Order-Tracking-Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_supported_gemini_model
```

Obtain an API key through Google AI Studio.

Never upload your actual `.env` file or API key to GitHub.

## Running the AI Agent

```bash
python main.py
```

## Running the FastAPI Server

```bash
uvicorn api:app --reload
```

API base URL:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### Triage Endpoint

**POST /triage**

Example request:

```json
{
  "ticket_id": "TEST-001",
  "subject": "My order is delayed",
  "body": "My package has not arrived. Please check the delivery status.",
  "order_id": "A123"
}
```

The endpoint returns the ticket category, drafted reply, tool trace, policy sources, and escalation information.

## Evaluation

The project includes a ground-truth evaluation dataset containing 12 customer support tickets.

Run the evaluation:

```bash
python evaluate.py
```

The evaluation checks:

- Predicted category against expected category.
- Retrieved policy source against expected policy source.
- Overall pass/fail results.
- Category accuracy.
- Policy retrieval accuracy.
- API errors.

The evaluation script includes request pacing and retry handling for temporary API rate-limit and service errors.

### Latest Evaluation Results

| Metric | Result |
|---|---:|
| Total tickets | 12 |
| Passed | 12 |
| Failed | 0 |
| Category accuracy | 100% |
| Policy accuracy | 100% (6/6) |
| Overall accuracy | 100% |

These results represent one successful evaluation run on the included 12-ticket dataset, not a guarantee of production accuracy.

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

Latest unit test result: 6 tests passed.

## Logging

API request information is recorded locally in the logs directory for review.

Runtime log files are excluded from Git tracking.

## Safety and Guardrails

- Rejects invalid or empty ticket input.
- Handles API and agent execution errors.
- Uses policy evidence to support policy-related replies.
- Escalates unsupported policy questions.
- Avoids unsupported policy claims.
- Includes evaluation request pacing and retry handling.

## Known Limitations

- Requires an internet connection and a valid Gemini API key.
- Gemini API free-tier quotas and rate limits may affect request availability.
- Evaluation results depend on the included test dataset.
- The system is a prototype and requires additional testing before production deployment.
- Human review is recommended for sensitive or uncertain customer support cases.

## Future Improvements

- Expand the evaluation dataset.
- Improve classification using additional labelled tickets.
- Add batch ticket processing.
- Improve monitoring and analytics.
- Integrate with a production customer support platform.

## Security

Never commit API keys, passwords, environment files, or private customer information.

## Author

Shamini Govindharaj
