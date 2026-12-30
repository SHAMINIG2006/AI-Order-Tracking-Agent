
"""Evaluate the AI Ticket Triage API against ground-truth tickets."""

import json
import time
from pathlib import Path

import requests


BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "eval_tickets.json"
API_URL = "http://127.0.0.1:8000/triage"

REQUEST_TIMEOUT = 120
DELAY_BETWEEN_TICKETS = 20
MAX_RETRIES = 3


def load_evaluation_tickets():
    with DATASET_FILE.open("r", encoding="utf-8") as file:
        tickets = json.load(file)

    if not isinstance(tickets, list) or not tickets:
        raise ValueError("Evaluation dataset must contain tickets.")

    return tickets


def evaluate_ticket(ticket):
    payload = {
        "ticket_id": ticket["ticket_id"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "order_id": ticket.get("order_id")
    }

    expected_category = ticket["expected_category"]
    expected_policy = ticket.get("expected_policy_source")

    result = {
        "ticket_id": ticket["ticket_id"],
        "expected_category": expected_category,
        "actual_category": "ERROR",
        "category_pass": False,
        "policy_pass": None,
        "status": "ERROR",
        "error": None,
        "escalated": False
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                API_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()
            data = response.json()

            actual_category = data.get("category")
            result["actual_category"] = actual_category

            result["category_pass"] = (
                actual_category == expected_category
            )

            if expected_policy:
                actual_sources = [
                    item.get("source")
                    for item in data.get("policy_sources", [])
                    if isinstance(item, dict)
                ]

                result["policy_pass"] = (
                    expected_policy in actual_sources
                )

            result["escalated"] = data.get(
                "escalate_to_human", False
            )

            if result["category_pass"] and (
                result["policy_pass"] is not False
            ):
                result["status"] = "PASSED"
            else:
                result["status"] = "FAILED"

            return result

        except requests.exceptions.ConnectionError:
            result["error"] = (
                "Cannot connect to API. Start the FastAPI server first."
            )
            return result

        except requests.exceptions.Timeout:
            result["error"] = "API request timed out."
            return result

        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code

            if status_code in (429, 500, 502, 503, 504):
                wait_seconds = 60 * (attempt + 1)

                if attempt < MAX_RETRIES - 1:
                    print(
                        f"  Temporary API error {status_code}. "
                        f"Retrying in {wait_seconds} seconds..."
                    )
                    time.sleep(wait_seconds)
                    continue

            result["error"] = f"HTTP error: {status_code}"
            return result

        except (ValueError, KeyError) as exc:
            result["error"] = str(exc)
            return result

        except requests.exceptions.RequestException as exc:
            result["error"] = str(exc)
            return result

    return result


def main():
    print("\n" + "=" * 65)
    print("          AI TICKET TRIAGE - EVALUATION REPORT")
    print("=" * 65)

    try:
        tickets = load_evaluation_tickets()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Dataset error: {exc}")
        return

    total = len(tickets)
    results = []

    for index, ticket in enumerate(tickets):
        print(
            f"\nProcessing ticket {index + 1}/{total}: "
            f"{ticket['ticket_id']}"
        )

        result = evaluate_ticket(ticket)
        results.append(result)

        print(f"Expected: {result['expected_category']}")
        print(f"Actual:   {result['actual_category']}")

        if result["status"] == "ERROR":
            print("Category: NOT TESTED")
        else:
            print(
                "Category: "
                + ("PASS" if result["category_pass"] else "FAIL")
            )

        if ticket.get("expected_policy_source"):
            if result["policy_pass"] is None:
                print("Policy:   NOT TESTED")
            else:
                print(
                    "Policy:   "
                    + ("PASS" if result["policy_pass"] else "FAIL")
                )

        print(f"Result:   {result['status']}")

        if result["error"]:
            print(f"Error: {result['error']}")

        if result["escalated"]:
            print("Outcome:  Escalated to human")

        if index < total - 1:
            print(
                f"Waiting {DELAY_BETWEEN_TICKETS} seconds "
                "to respect API rate limits..."
            )
            time.sleep(DELAY_BETWEEN_TICKETS)

    passed = sum(r["status"] == "PASSED" for r in results)
    failed = sum(r["status"] == "FAILED" for r in results)
    errors = sum(r["status"] == "ERROR" for r in results)

    successful = total - errors

    category_passes = sum(
        r["category_pass"]
        for r in results
        if r["status"] != "ERROR"
    )

    policy_results = [
        r for r in results if r["policy_pass"] is not None
    ]

    policy_passes = sum(
        r["policy_pass"] for r in policy_results
    )

    policy_expected = sum(
        bool(ticket.get("expected_policy_source"))
        for ticket in tickets
    )

    category_accuracy = (
        category_passes / successful * 100
        if successful else 0.0
    )

    policy_accuracy = (
        policy_passes / len(policy_results) * 100
        if policy_results else 0.0
    )

    overall_accuracy = passed / total * 100

    print("\n" + "=" * 65)
    print("                 FINAL SUMMARY")
    print("=" * 65)
    print(f"Total tickets:       {total}")
    print(f"Passed:              {passed}")
    print(f"Failed:              {failed}")
    print(f"API errors:          {errors}")
    print(f"Successful requests: {successful}")

    print(
        f"Category accuracy:   {category_accuracy:.2f}% "
        f"({category_passes}/{successful})"
    )

    print(
        f"Policy checks:       {policy_passes}/"
        f"{len(policy_results)} tested"
    )

    print(
        f"Policy not tested:   "
        f"{policy_expected - len(policy_results)}"
    )

    print(
        f"Policy accuracy:     {policy_accuracy:.2f}%"
    )

    print(
        f"Overall accuracy:    {overall_accuracy:.2f}%"
    )
    print("=" * 65)

    if errors:
        print(
            "\nWARNING: Some tickets could not be evaluated. "
            "Do not treat API errors as successful tests."
        )


if __name__ == "__main__":
    main()
