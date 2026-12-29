import unittest
from types import SimpleNamespace
from unittest.mock import patch

import main


class FakeResponse:
    def __init__(self):
        self.function_calls = [SimpleNamespace(
            name="classify_ticket_category",
            args={"text": "refund delivery login error"},
        )]
        self.candidates = [SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))]
        self.text = None


class FakeModels:
    def __init__(self):
        self.request_count = 0

    def generate_content(self, model, contents, config):
        self.request_count += 1
        return FakeResponse()


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


class TestSafetyCap(unittest.TestCase):
    def test_agent_stops_after_two_tool_rounds(self):
        fake = FakeClient()
        result = main.run_agent(
            {"ticket_id": "TEST001", "subject": "Safety cap", "message": "refund delivery login error"},
            client_override=fake,
            max_tool_rounds=2,
        )
        self.assertEqual(result["tool_rounds"], 2)
        self.assertTrue(result["safety_cap_reached"])
        self.assertEqual(len(result["tools_called"]), 2)
        self.assertEqual(fake.models.request_count, 3)
        self.assertTrue(result["drafted_reply"])

    def test_accepts_fake_response_without_function_calls_attribute(self):
        class ResponseWithoutDirectCalls:
            text = "Completed"
            candidates = [SimpleNamespace(content=SimpleNamespace(parts=[]))]
        self.assertEqual(main._function_calls(ResponseWithoutDirectCalls()), [])
        self.assertEqual(main._response_text(ResponseWithoutDirectCalls()), "Completed")

    def test_shipping_classification(self):
        self.assertEqual(main.classify_ticket_category("My package is delayed"), "shipping")

    def test_billing_classification(self):
        self.assertEqual(main.classify_ticket_category("I was charged twice"), "billing")

    def test_refund_takes_priority_over_delivery_word(self):
        self.assertEqual(main.classify_ticket_category("Refund for damaged delivery"), "billing")

    def test_bug_classification(self):
        self.assertEqual(main.classify_ticket_category("My application crashes"), "bug")

    def test_other_classification(self):
        self.assertEqual(main.classify_ticket_category("What are your store timings?"), "other")

    def test_order_lookup(self):
        result = main.lookup_order_status("A123")
        self.assertTrue(result["found"])
        self.assertEqual(result["status"], "Shipped")

    def test_refund_check_is_not_approval(self):
        result = main.check_refund_eligibility("A127")
        self.assertTrue(result["eligible"])
        self.assertFalse(result["approval"])

    def test_customer_lookup(self):
        result = main.lookup_customer("arun@example.com")
        self.assertTrue(result["found"])
        self.assertEqual(result["name"], "Arun")

    def test_invalid_tool_round_limit(self):
        with self.assertRaises(ValueError):
            main.run_agent({"message": "hello"}, client_override=FakeClient(), max_tool_rounds=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
