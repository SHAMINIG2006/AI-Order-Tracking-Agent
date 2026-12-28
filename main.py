
import os
import json
import time
import logging

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==========================================
# 1. SAMPLE ORDER DATABASE
# ==========================================

ORDERS = {
    "A123": {
        "customer": "Arun",
        "email": "arun@example.com",
        "status": "Shipped",
        "delivery": "28 December 2026"
    },
    "A124": {
        "customer": "Priya",
        "email": "priya@example.com",
        "status": "Processing",
        "delivery": "30 December 2026"
    },
    "A125": {
        "customer": "Karthik",
        "email": "karthik@example.com",
        "status": "Delivered",
        "delivery": "25 December 2026"
    },
    "A126": {
        "customer": "Divya",
        "email": "divya@example.com",
        "status": "Out for delivery",
        "delivery": "27 December 2026"
    },
    "A127": {
        "customer": "Rahul",
        "email": "rahul@example.com",
        "status": "Cancelled",
        "delivery": "Not applicable"
    },
    "A128": {
        "customer": "Meena",
        "email": "meena@example.com",
        "status": "Processing",
        "delivery": "31 December 2026"
    }
}


# ==========================================
# 2. SAMPLE CUSTOMER DATABASE
# ==========================================

CUSTOMERS = {
    "arun@example.com": {
        "name": "Arun",
        "city": "Chennai",
        "membership": "Gold"
    },
    "priya@example.com": {
        "name": "Priya",
        "city": "Coimbatore",
        "membership": "Silver"
    },
    "karthik@example.com": {
        "name": "Karthik",
        "city": "Madurai",
        "membership": "Gold"
    },
    "divya@example.com": {
        "name": "Divya",
        "city": "Trichy",
        "membership": "Silver"
    },
    "rahul@example.com": {
        "name": "Rahul",
        "city": "Salem",
        "membership": "Bronze"
    },
    "meena@example.com": {
        "name": "Meena",
        "city": "Thanjavur",
        "membership": "Gold"
    }
}


# ==========================================
# 3. TOOL 1: LOOKUP ORDER STATUS
# ==========================================

def check_refund_eligibility(order_id: str) -> str:

    order_id = str(order_id).strip().upper()

    if order_id not in orders:
        return f"Order {order_id} was not found."

    if orders[order_id]["refund_eligible"]:
        return f"Order {order_id} is eligible for a refund."

    return f"Order {order_id} is not currently eligible for a refund."


# ==========================================
# 4. TOOL 2: LOOKUP CUSTOMER
# ==========================================

def lookup_customer(email: str) -> dict:

    email = email.strip().lower()

    if email in CUSTOMERS:
        return {
            "found": True,
            "email": email,
            **CUSTOMERS[email]
        }

    return {
        "found": False,
        "email": email,
        "message": "Customer not found"
    }


# ==========================================
# 5. DEFINE BOTH TOOL SCHEMAS
# ==========================================

order_tool = types.FunctionDeclaration(
    name="lookup_order_status",
    description=(
        "Look up the shipping status of an order "
        "using its order ID."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Order ID, for example A123"
            }
        },
        "required": ["order_id"]
    }
)


customer_tool = types.FunctionDeclaration(
    name="lookup_customer",
    description=(
        "Look up customer information using their email address."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "Customer email address"
            }
        },
        "required": ["email"]
    }
)


agent_tools = types.Tool(
    function_declarations=[
        order_tool,
        customer_tool
    ]
)


# ==========================================
# 6. CONNECT TO GEMINI
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL")

if not API_KEY:
    raise ValueError("API key missing in .env file")

if not MODEL:
    raise ValueError("Model name missing in .env file")

client = genai.Client(api_key=API_KEY)


# ==========================================
# 7. EXECUTE REQUESTED TOOLS
# ==========================================

def execute_tool(function_call):

    print("\n========== TOOL CALL ==========")
    print("Function name:", function_call.name)
    print("Arguments:", function_call.args)

    if function_call.name == "lookup_order_status":

        result = lookup_order_status(
            function_call.args["order_id"]
        )

    elif function_call.name == "lookup_customer":

        result = lookup_customer(
            function_call.args["email"]
        )

    else:
        raise ValueError(
            f"Unknown function: {function_call.name}"
        )

    print("\n========== PYTHON TOOL RESULT ==========")
    print(result)

    return types.Part.from_function_response(
    name=function_call.name,
    response=result
)


# ==========================================
# 8. MAIN GEMINI TOOL-CALLING LOGIC
# ==========================================

def ask_gemini(user_message):

    print("\nConnecting to Gemini...")

    # First request: Gemini decides which tools to call

    response = client.models.generate_content(
        model=MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            tools=[agent_tools],
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )
    )

    print("\n========== RAW GEMINI RESPONSE ==========")
    print(response)

    function_calls = response.function_calls

    if not function_calls:
        print("\n========== AI RESPONSE ==========")
        print(response.text)
        return

    # Execute every requested function

    tool_results = []

    if order_id:

        tool_result = execute_tool(function_call)

        tool_results.append(tool_result)

    # Send the original question, model tool-call,
    # and tool results back to Gemini.

    user_content = types.Content(
        role="user",
        parts=[
            types.Part.from_text(text=user_message)
        ]
    )

    model_content = response.candidates[0].content

    tool_content = types.Content(
        role="user",
        parts=tool_results
    )

    # Second request: Gemini generates final answer

    final_response = client.models.generate_content(
        model=MODEL,
        contents=[
            user_content,
            model_content,
            tool_content
        ],
        config=types.GenerateContentConfig(
            tools=[agent_tools]
        )
    )

    print("\n========== FINAL AI RESPONSE ==========")
    print(final_response.text)


# ==========================================
# 9. MAIN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("==========================================")
    print("       AI ORDER TRACKING AGENT")
    print("==========================================")
    print("Available tools:")
    print("1. lookup_order_status(order_id)")
    print("2. lookup_customer(email)")
    print("==========================================")

    while True:

        user_message = input(
            "\nEnter your question (or type exit): "
        ).strip()

        if user_message.lower() == "exit":

            print("\nThank you for using AI Order Tracking Agent!")
            break

        if not user_message:
            print("Please enter a question.")
            continue

        try:
            ask_gemini(user_message)

        except Exception as error:

            print("\n========== ERROR ==========")
            print(type(error).__name__, ":", error)
            print("\nPlease check your API key, model and internet connection.")
