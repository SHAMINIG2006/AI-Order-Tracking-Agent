# AI Support Ticket Triage Agent

## Project Overview
An AI-powered support ticket triage agent built using Python and Google's Gemini API. It classifies customer support tickets, checks order status, and verifies refund eligibility.

## Features
- Classifies tickets into Billing, Shipping, Bug, and Other.
- Looks up order status.
- Checks refund eligibility.
- Supports multi-turn tool calling.
- Includes a maximum tool-round safety limit.
- Provides a local fallback when Gemini API quota is unavailable.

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