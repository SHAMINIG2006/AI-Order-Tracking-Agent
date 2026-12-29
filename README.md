
# AI Order Tracking Agent with RAG

## Project Overview

An AI-powered customer support ticket
triage agent built using Python and
Google Gemini API.

This project combines tool calling with
Retrieval-Augmented Generation (RAG)
to generate policy-grounded customer replies.

## Technologies Used

- Python
- Google Gemini API
- google-genai
- python-dotenv

## Project Files
- `main.py` – Main agent implementation.
- `tickets.json` – Sample customer support tickets.
- `test_safety_cap.py` – Automated tests.
- `.env.example` – Example environment configuration.

## Setup Instructions

1. Clone this repository.
2. Install dependencies:

   ```bash
   pip install google-genai python-dotenv
   ```

3. Create a `.env` file and add your Gemini API key:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

4. Run the agent:

   ```bash
   python main.py
   ```

5. Run tests:

   ```bash
   python -m unittest test_safety_cap.py -v
   ```

## Note
Do not upload your actual `.env` file or API key to GitHub.