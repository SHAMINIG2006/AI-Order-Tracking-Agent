
"""FastAPI wrapper for the existing AI Order Tracking Agent."""

import asyncio
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

import main


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="AI Order Tracking and Ticket Triage API",
    description="Week 4 API for the AI Ticket Triage Agent",
    version="1.0.0",
)

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "triage.log"

logger = logging.getLogger("triage_api")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    logger.addHandler(handler)

AGENT_TIMEOUT_SECONDS = 60
RATE_LIMIT = 30
RATE_WINDOW_SECONDS = 60

request_history = defaultdict(list)
rate_lock = Lock()


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------

class TriageRequest(BaseModel):

    ticket_id: str = Field(
        default="TICKET-UNKNOWN",
        max_length=100
    )

    subject: str = Field(
        min_length=1,
        max_length=300
    )

    body: str = Field(
        min_length=1,
        max_length=5000
    )

    order_id: Optional[str] = Field(
        default=None,
        max_length=50
    )

    @field_validator("subject", "body")
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Subject and body cannot be empty.")

        return value


# --------------------------------------------------
# CATEGORY CONFIDENCE ESTIMATION
# --------------------------------------------------

CATEGORY_KEYWORDS = {
    "billing": {
        "refund", "payment", "charged", "billing",
        "invoice", "transaction", "money back"
    },

    "shipping": {
        "delivery", "delayed", "delay", "shipping",
        "shipped", "tracking", "package", "parcel",
        "courier", "shipment"
    },

    "bug": {
        "bug", "error", "crash", "crashes",
        "not working", "login", "app",
        "application", "technical"
    },
}


def estimate_category_confidence(message: str) -> float:

    text = message.lower()

    matched_categories = []

    for category, keywords in CATEGORY_KEYWORDS.items():

        if any(keyword in text for keyword in keywords):
            matched_categories.append(category)

    if len(matched_categories) == 0:
        return 0.30

    if len(matched_categories) == 1:
        return 0.90

    return 0.55


# --------------------------------------------------
# HUMAN ESCALATION
# --------------------------------------------------

def escalation_response(
    ticket_id: str,
    category: str,
    confidence: float,
    reason: str,
    tools_called=None,
):

    return {
        "ticket_id": ticket_id,
        "category": category,
        "category_confidence": confidence,
        "status": "escalated",
        "escalate_to_human": True,
        "escalation_reason": reason,
        "drafted_reply": (
            "Thank you for contacting DemoStore support. "
            "Your request needs further review by a human "
            "support representative. We cannot safely confirm "
            "the requested information automatically."
        ),
        "tools_used": tools_called or [],
        "policy_sources": [],
    }


# --------------------------------------------------
# BASIC RATE LIMITING
# --------------------------------------------------

def check_rate_limit(client_ip: str):

    current_time = time.monotonic()

    with rate_lock:

        recent_requests = [
            timestamp
            for timestamp in request_history[client_ip]
            if current_time - timestamp < RATE_WINDOW_SECONDS
        ]

        if len(recent_requests) >= RATE_LIMIT:
            return False

        recent_requests.append(current_time)
        request_history[client_ip] = recent_requests

    return True


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "AI Ticket Triage API is running",
        "version": "1.0.0",
        "endpoint": "/triage",
        "documentation": "/docs",
    }


# --------------------------------------------------
# MAIN TRIAGE ENDPOINT
# --------------------------------------------------

@app.post("/triage")
async def triage_ticket(
    ticket: TriageRequest,
    request: Request
):

    client_ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    if not check_rate_limit(client_ip):

        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later."
        )

    ticket_id = ticket.ticket_id

    message = f"{ticket.subject}\n{ticket.body}"

    category = main.classify_ticket_category(message)

    confidence = estimate_category_confidence(message)

    policy_required = main._policy_question(message)

    # --------------------------------------------------
    # GUARDRAIL 1: LOW CONFIDENCE
    # --------------------------------------------------

    if confidence < 0.65:

        result = escalation_response(
            ticket_id=ticket_id,
            category=category,
            confidence=confidence,
            reason="Category confidence is too low."
        )

        logger.info(
            "ticket_id=%s category=%s tools=%s status=%s",
            ticket_id,
            category,
            [],
            "escalated"
        )

        return result

    # --------------------------------------------------
    # CALL EXISTING AGENT
    # --------------------------------------------------

    agent_ticket = {
        "ticket_id": ticket_id,
        "subject": ticket.subject,
        "message": ticket.body,
        "order_id": ticket.order_id,
    }

    try:

        result = await asyncio.wait_for(
            asyncio.to_thread(
                main.run_agent,
                agent_ticket
            ),
            timeout=AGENT_TIMEOUT_SECONDS
        )

    except asyncio.TimeoutError:

        logger.exception(
            "Agent timeout for ticket %s",
            ticket_id
        )

        raise HTTPException(
            status_code=504,
            detail="Agent request timed out. Please retry later."
        )

    except Exception as exc:

        logger.exception(
            "Agent failed for ticket %s",
            ticket_id
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Agent service is temporarily unavailable. "
                f"Error type: {type(exc).__name__}"
            )
        )

    # --------------------------------------------------
    # EXTRACT TOOL INFORMATION
    # --------------------------------------------------

    tools_called = result.get("tools_called", [])

    policy_sources = result.get("policy_sources", [])

    # --------------------------------------------------
    # GUARDRAIL 2: POLICY WITHOUT TOOL CALL
    # --------------------------------------------------

    if policy_required and (
        "search_policy_docs" not in tools_called
        or not result.get("policy_retrieved", False)
    ):

        response = escalation_response(
            ticket_id=ticket_id,
            category=result.get("category", category),
            confidence=confidence,
            reason="Required policy evidence was not retrieved.",
            tools_called=tools_called
        )

        logger.info(
            "ticket_id=%s category=%s tools=%s status=%s",
            ticket_id,
            response["category"],
            tools_called,
            "escalated"
        )

        return response

    # --------------------------------------------------
    # NORMAL RESPONSE
    # --------------------------------------------------

    response = {
        "ticket_id": ticket_id,
        "category": result.get("category", category),
        "category_confidence": confidence,
        "status": "completed",
        "escalate_to_human": False,
        "escalation_reason": None,
        "drafted_reply": result.get("drafted_reply", ""),
        "tools_used": tools_called,
        "policy_sources": policy_sources,
    }

    logger.info(
        "ticket_id=%s category=%s tools=%s status=%s",
        ticket_id,
        response["category"],
        tools_called,
        "completed"
    )

    return response
