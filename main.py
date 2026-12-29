"""AI Order Tracking Agent: Week 2 tools + tool-callable Policy RAG."""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
try:
    from google import genai
    from google.genai import types
except ImportError:  # Allows offline unit tests; real API use requires google-genai.
    from types import SimpleNamespace

    class _FallbackPart:
        @staticmethod
        def from_text(text):
            return SimpleNamespace(text=text)

        @staticmethod
        def from_function_response(name, response):
            return SimpleNamespace(function_response={"name": name, "response": response})

    class _FallbackTypes:
        Part = _FallbackPart
        Content = staticmethod(lambda **kwargs: SimpleNamespace(**kwargs))
        FunctionDeclaration = staticmethod(lambda **kwargs: SimpleNamespace(**kwargs))
        Tool = staticmethod(lambda **kwargs: SimpleNamespace(**kwargs))
        GenerateContentConfig = staticmethod(lambda **kwargs: SimpleNamespace(**kwargs))
        AutomaticFunctionCallingConfig = staticmethod(lambda **kwargs: SimpleNamespace(**kwargs))

    types = _FallbackTypes()

    class _UnavailableGenAI:
        @staticmethod
        def Client(*args, **kwargs):
            raise RuntimeError("google-genai is not installed. Run: pip install -r requirements.txt")

    genai = _UnavailableGenAI()

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("order_agent")

# ------------------------- Sample demo data -------------------------
ORDERS = {
    "A123": {"customer": "Arun", "email": "arun@example.com", "status": "Shipped", "delivery": "28 December 2026"},
    "A124": {"customer": "Priya", "email": "priya@example.com", "status": "Processing", "delivery": "30 December 2026"},
    "A125": {"customer": "Karthik", "email": "karthik@example.com", "status": "Delivered", "delivery": "25 December 2026"},
    "A126": {"customer": "Divya", "email": "divya@example.com", "status": "Out for delivery", "delivery": "27 December 2026"},
    "A127": {"customer": "Rahul", "email": "rahul@example.com", "status": "Cancelled", "delivery": "Not applicable"},
    "A128": {"customer": "Meena", "email": "meena@example.com", "status": "Processing", "delivery": "31 December 2026"},
}
CUSTOMERS = {
    "arun@example.com": {"name": "Arun", "city": "Chennai", "membership": "Gold"},
    "priya@example.com": {"name": "Priya", "city": "Coimbatore", "membership": "Silver"},
    "karthik@example.com": {"name": "Karthik", "city": "Madurai", "membership": "Gold"},
    "divya@example.com": {"name": "Divya", "city": "Trichy", "membership": "Silver"},
    "rahul@example.com": {"name": "Rahul", "city": "Salem", "membership": "Bronze"},
    "meena@example.com": {"name": "Meena", "city": "Thanjavur", "membership": "Gold"},
}

# ------------------------- Week 2 tools -------------------------
def classify_ticket_category(text: str) -> str:
    message = str(text or "").lower()
    # Billing/refund is checked before generic delivery terms so "refund for
    # damaged delivery" is not automatically misclassified as shipping.
    if any(w in message for w in ("refund", "payment", "charged", "billing", "invoice", "transaction", "money back")):
        return "billing"
    if any(w in message for w in ("delivery", "delayed", "delay", "shipping", "shipped", "tracking", "package", "parcel", "courier", "shipment", "out for delivery")):
        return "shipping"
    if any(w in message for w in ("bug", "error", "crash", "crashes", "not working", "login", "app", "application", "technical")):
        return "bug"
    return "other"


def lookup_order_status(order_id: str) -> dict:
    normalized = str(order_id or "").strip().upper()
    order = ORDERS.get(normalized)
    if not order:
        return {"found": False, "order_id": normalized, "message": f"Order {normalized or '(empty)'} was not found."}
    return {"found": True, "order_id": normalized, **order}


def check_refund_eligibility(order_id: str) -> dict:
    normalized = str(order_id or "").strip().upper()
    order = ORDERS.get(normalized)
    if not order:
        return {"found": False, "order_id": normalized, "eligible": None, "message": "Order was not found."}
    # This demo status check is not a refund decision or approval.
    return {
        "found": True, "order_id": normalized,
        "eligible": order["status"].lower() == "cancelled",
        "approval": False,
        "message": "Basic sample-database status check only; written policy and support approval are still required.",
        "order_status": order["status"],
    }


def lookup_customer(email: str) -> dict:
    normalized = str(email or "").strip().lower()
    customer = CUSTOMERS.get(normalized)
    if not customer:
        return {"found": False, "email": normalized, "message": "Customer not found."}
    return {"found": True, "email": normalized, **customer}


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    # Lazy import keeps tests and non-policy Week 2 tools usable without API calls.
    from policy_rag import search_policy_docs as rag_search
    return rag_search(query=query, top_k=top_k)

# ------------------------- Gemini tool declarations -------------------------
def _declaration(name: str, description: str, properties: dict, required: list[str]):
    return types.FunctionDeclaration(
        name=name, description=description,
        parameters_json_schema={"type": "object", "properties": properties, "required": required},
    )

FUNCTION_DECLARATIONS = [
    _declaration("classify_ticket_category", "Classify a customer support message.", {"text": {"type": "string"}}, ["text"]),
    _declaration("lookup_order_status", "Look up an order using its order ID.", {"order_id": {"type": "string"}}, ["order_id"]),
    _declaration("check_refund_eligibility", "Check a sample order status; this never approves a refund.", {"order_id": {"type": "string"}}, ["order_id"]),
    _declaration("lookup_customer", "Look up a customer using email.", {"email": {"type": "string"}}, ["email"]),
    _declaration("search_policy_docs", "Search written company policy documents. MUST be called before drafting any response about refunds, return windows, refund processing deadlines, shipping estimates, cancellations, replacements, warranty, or escalation. Cite returned source and chunk_id. Never infer a policy from a related but unsupported chunk.", {
        "query": {"type": "string", "description": "Focused question about the requested policy."},
        "top_k": {"type": "integer", "description": "Number of chunks, normally 3."},
    }, ["query"]),
]
AGENT_TOOLS = [types.Tool(function_declarations=FUNCTION_DECLARATIONS)]

SYSTEM_INSTRUCTION = """You are an AI customer-support ticket assistant for the fictional DemoStore company.

TOOL RULES
- Use classify_ticket_category when classification is useful.
- Use lookup_order_status for order status or delivery-date questions. Never invent order facts.
- Use lookup_customer when customer details are needed.
- Use check_refund_eligibility only as a sample database status check; it is NOT approval.
- Before drafting any response that mentions refunds, return deadlines/conditions, shipping timeframes, cancellations, replacements, warranties, or escalation rules, call search_policy_docs. This must happen before the draft.

POLICY GROUNDING
- Use only the exact retrieved policy text as evidence for company-policy claims.
- Cite each policy claim with the exact source filename and chunk_id returned by search_policy_docs.
- A high similarity score or a related topic is not proof that the requested policy exists.
- If retrieval status is not_found/error or there is no direct evidence for the requested policy, say: "I cannot confirm this policy from the available company documentation." Offer human support. Do not guess or fill gaps with general knowledge.
- Never invent policy timelines, fees, conditions, exceptions, warranty coverage, eligibility, or promises.
- Do not say a refund, return, cancellation, or replacement is approved unless an authorized approval tool explicitly confirms it. No current tool grants that approval.

OUTPUT
- Give a polite, concise customer-facing draft.
- Add a "Policy sources" section listing exact source filename and chunk_id when policy evidence was used.
- If no policy source supports a policy claim, do not make that claim.
"""

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
client = genai.Client(api_key=API_KEY) if API_KEY else None


def _get_client(client_override=None):
    if client_override is not None:
        return client_override
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env (never commit .env).")
    return client


def _plain_args(args: Any) -> dict:
    if args is None:
        return {}
    if isinstance(args, dict):
        return args
    try:
        return dict(args)
    except (TypeError, ValueError):
        return {}


def _dispatch_tool(name: str, args: dict) -> Any:
    if name == "classify_ticket_category":
        return {"category": classify_ticket_category(args.get("text", ""))}
    if name == "lookup_order_status":
        return lookup_order_status(args.get("order_id", ""))
    if name == "check_refund_eligibility":
        return check_refund_eligibility(args.get("order_id", ""))
    if name == "lookup_customer":
        return lookup_customer(args.get("email", ""))
    if name == "search_policy_docs":
        top_k = args.get("top_k", 3)
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            top_k = 3
        return search_policy_docs(str(args.get("query", "")), top_k=top_k)
    return {"status": "error", "message": f"Unknown tool: {name}"}


def _function_calls(response) -> list:
    """Support both response.function_calls and candidate.parts fake/SDK shapes."""
    direct = getattr(response, "function_calls", None)
    if direct:
        return list(direct)
    calls = []
    for candidate in (getattr(response, "candidates", None) or []):
        content = getattr(candidate, "content", None)
        for part in (getattr(content, "parts", None) or []):
            call = getattr(part, "function_call", None)
            if call is not None:
                calls.append(call)
    return calls


def _response_text(response) -> str:
    value = getattr(response, "text", None)
    if value:
        return str(value).strip()
    pieces = []
    for candidate in (getattr(response, "candidates", None) or []):
        content = getattr(candidate, "content", None)
        for part in (getattr(content, "parts", None) or []):
            text_value = getattr(part, "text", None)
            if text_value:
                pieces.append(str(text_value))
    return "\n".join(pieces).strip()


def _policy_question(message: str) -> bool:
    text = message.lower()
    terms = ("refund", "return", "shipping", "delivery time", "delivery estimate", "how many days", "cancel", "cancellation", "replacement", "warranty", "guarantee", "escalat", "policy")
    return any(term in text for term in terms)


def _safe_policy_fallback() -> str:
    return ("Thank you for contacting DemoStore support. I cannot confirm this policy "
            "from the available company documentation. A support representative "
            "will need to review your question before we can provide a policy-specific answer.")


def run_agent(ticket: dict, client_override=None, max_tool_rounds: int = 5) -> dict:
    if not isinstance(ticket, dict):
        raise TypeError("ticket must be a dictionary.")
    if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, int) or max_tool_rounds < 1:
        raise ValueError("max_tool_rounds must be a positive integer.")

    ticket_id = str(ticket.get("ticket_id", "UNKNOWN"))
    subject = str(ticket.get("subject", "Customer support request"))
    message = str(ticket.get("message", "") or subject).strip()
    order_id = ticket.get("order_id")
    category = classify_ticket_category(message)
    policy_required = _policy_question(message)
    tools_called, policy_sources, policy_statuses = [], [], []
    tool_rounds = 0

    active_client = _get_client(client_override)
    model_name = MODEL
    prompt = (f"Ticket ID: {ticket_id}\nSubject: {subject}\nCustomer message: {message}\n"
              f"Order ID, if supplied: {order_id or 'Not supplied'}\n\n"
              "Analyze the ticket and call the necessary tools before drafting. "
              "For any policy question, search the policy documents first.")
    conversation = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    config = types.GenerateContentConfig(
        tools=AGENT_TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        system_instruction=SYSTEM_INSTRUCTION,
    )

    response = active_client.models.generate_content(model=model_name, contents=conversation, config=config)
    while _function_calls(response) and tool_rounds < max_tool_rounds:
        calls = _function_calls(response)
        candidates = getattr(response, "candidates", None) or []
        model_content = getattr(candidates[0], "content", None) if candidates else None
        if model_content is not None:
            conversation.append(model_content)
        function_response_parts = []

        for call in calls:
            name = getattr(call, "name", "")
            args = _plain_args(getattr(call, "args", None))
            tools_called.append(name)
            logger.info("TOOL CALL: %s | %s", name, args)
            result = _dispatch_tool(name, args)
            logger.info("TOOL RESULT: %s", json.dumps(result, ensure_ascii=False, default=str))
            if name == "classify_ticket_category":
                category = result.get("category", category)
            if name == "search_policy_docs":
                policy_statuses.append(result.get("status", "error"))
                for item in result.get("results", []):
                    policy_sources.append({"source": item.get("source"), "chunk_id": item.get("chunk_id"), "similarity": item.get("similarity")})
            function_response_parts.append(types.Part.from_function_response(name=name, response={"result": result}))

        tool_rounds += 1
        conversation.append(types.Content(role="user", parts=function_response_parts))
        response = active_client.models.generate_content(model=model_name, contents=conversation, config=config)

    safety_cap_reached = bool(_function_calls(response))
    if safety_cap_reached:
        drafted_reply = ("Thank you for contacting support. I could not complete all required checks automatically. "
                         "A support representative must review this request before any policy or order commitment is made.")
    else:
        drafted_reply = _response_text(response) or "We could not generate a complete response. Please contact support for review."

    # Fail closed: if the user asked about policy and the model failed to retrieve
    # evidence, do not trust a free-form model answer that may contain a guess.
    policy_was_called = "search_policy_docs" in tools_called
    if policy_required and (not policy_was_called or not policy_sources or any(s in ("not_found", "error") for s in policy_statuses)):
        drafted_reply = _safe_policy_fallback()
    elif policy_sources:
        citation_lines = [f"- {item['source']} — {item['chunk_id']}" for item in policy_sources]
        if "Policy sources" not in drafted_reply:
            drafted_reply += "\n\nPolicy sources:\n" + "\n".join(dict.fromkeys(citation_lines))

    return {
        "ticket_id": ticket_id,
        "category": category,
        "tool_rounds": tool_rounds,
        "tools_called": tools_called,
        "safety_cap_reached": safety_cap_reached,
        "drafted_reply": drafted_reply,
        "policy_sources": policy_sources,
        "policy_required": policy_required,
        "policy_retrieved": bool(policy_sources),
    }


def ask_gemini(user_message: str) -> dict:
    result = run_agent({"ticket_id": "INTERACTIVE", "subject": "Customer question", "message": user_message})
    print("\n========== AGENT RESULT ==========")
    print("Category:", result["category"])
    print("Tools called:", result["tools_called"])
    print("Tool rounds:", result["tool_rounds"])
    print("Safety cap reached:", result["safety_cap_reached"])
    print("\n========== CUSTOMER REPLY ==========")
    print(result["drafted_reply"])
    return result


if __name__ == "__main__":
    print("=" * 54)
    print("AI ORDER TRACKING & POLICY RAG AGENT")
    print("Available tools: classify_ticket_category, lookup_order_status,")
    print("check_refund_eligibility, lookup_customer, search_policy_docs")
    print("Type 'exit' to quit.")
    while True:
        try:
            question = input("\nEnter your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if question.lower() == "exit":
            print("Goodbye!")
            break
        if not question:
            print("Please enter a question.")
            continue
        try:
            ask_gemini(question)
        except Exception as exc:
            logger.exception("Agent request failed")
            print(f"\nAgent error: {type(exc).__name__}: {exc}")
            print("Check API quota, model availability, internet connection, and .env settings.")
