
import unittest
from types import SimpleNamespace

from main import (
    run_agent,
    classify_ticket_category,
    lookup_order_status,
    check_refund_eligibility
)


# ============================================================
# FAKE GEMINI RESPONSE
# ============================================================

class FakeResponse:

    def __init__(self):

        self.function_calls = [
            SimpleNamespace(
                name="classify_ticket_category",
                args={
                    "text": "refund delivery login error"
                }
            )
        ]

        self.candidates = [
            SimpleNamespace(
                content=SimpleNamespace(
                    role="model",
                    parts=[]
                )
            )
        ]

        self.text = None


# ============================================================
# FAKE GEMINI CLIENT
# ============================================================

class FakeModels:

    def __init__(self):
        self.request_count = 0

    def generate_content(self, model, contents, config):

        self.request_count += 1

        return FakeResponse()


class FakeClient:

    def __init__(self):
        self.models = FakeModels()


# ============================================================
# UNIT TESTS
# ============================================================

class TestSupportAgent(unittest.TestCase):

    def test_safety_cap(self):

        fake_client = FakeClient()

        ticket = {
            "ticket_id": "TEST001",
            "subject": "Safety cap test",
            "message": "refund delivery login error",
            "order_id": None
        }

        result = run_agent(
            ticket,
            client_override=fake_client,
            max_tool_rounds=2
        )

        self.assertEqual(result["tool_rounds"], 2)
        self.assertTrue(result["safety_cap_reached"])
        self.assertEqual(len(result["tools_called"]), 2)
        self.assertEqual(result["category"], "shipping")
        self.assertEqual(fake_client.models.request_count, 3)
        self.assertTrue(result["drafted_reply"])

    def test_shipping_classification(self):

        self.assertEqual(
            classify_ticket_category("My package is delayed"),
            "shipping"
        )

    def test_billing_classification(self):

        self.assertEqual(
            classify_ticket_category("I was charged twice"),
            "billing"
        )

    def test_bug_classification(self):

        self.assertEqual(
            classify_ticket_category("My application crashes"),
            "bug"
        )

    def test_other_classification(self):

        self.assertEqual(
            classify_ticket_category("What are your store timings?"),
            "other"
        )

    def test_order_lookup(self):

        self.assertIn(
            "Delivered",
            lookup_order_status("A123")
        )

    def test_refund_eligibility(self):

        self.assertIn(
            "eligible",
            check_refund_eligibility("A123")
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
