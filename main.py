
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types


# =====================================
# 1. SAMPLE ORDER DATABASE
# =====================================

ORDERS = {
    "A123": {
        "customer": "Arun",
        "status": "Shipped",
        "delivery": "28 December 2026"
    },
    "A124": {
        "customer": "Priya",
        "status": "Processing",
        "delivery": "30 December 2026"
    },
    "A125": {
        "customer": "Karthik",
        "status": "Delivered",
        "delivery": "25 December 2026"
    },
    "A126": {
        "customer": "Divya",
        "status": "Out for delivery",
        "delivery": "27 December 2026"
    },
    "A127": {
        "customer": "Rahul",
        "status": "Cancelled",
        "delivery": "Not applicable"
    },
    "A128": {
        "customer": "Meena",
        "status": "Processing",
        "delivery": "31 December 2026"
    }
}


# =====================================
# 2. PYTHON TOOL FUNCTION
# =====================================

def lookup_order_status(order_id: str) -> dict:

    order_id = order_id.strip().upper()

    if order_id in ORDERS:
        return {
            "found": True,
            "order_id": order_id,
            **ORDERS[order_id]
        }

    return {
        "found": False,
        "order_id": order_id,
        "message": "Order not found"
    }


# =====================================
# 3. DEFINE TOOL SCHEMA
# =====================================

order_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="lookup_order_status",
            description=(
                "Look up the shipping status of an order "
                "using its order ID. Use this tool whenever "
                "the user asks about an order's status."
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
    ]
)


# =====================================
# 4. CONNECT TO GEMINI
# =====================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL")

if not API_KEY:
    raise ValueError("API key missing in .env file")

if not MODEL:
    raise ValueError("Model name missing in .env file")

client = genai.Client(api_key=API_KEY)


# =====================================
# 5. TOOL CALLING FUNCTION
# =====================================

def ask_gemini(user_message):

    print("\nConnecting to Gemini...")

    # Send user question to Gemini
    response = client.models.generate_content(
        model=MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            tools=[order_tool],
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )
    )

    # Display raw response
    print("\n========== RAW GEMINI RESPONSE ==========")
    print(response)

    # Read function calls
    function_calls = response.function_calls

    if not function_calls:
        print("\nNo tool call was requested.")
        print("Gemini response:", response.text)
        return

    # Prepare tool results
    tool_results = []

    for function_call in function_calls:

        print("\n========== TOOL CALL ==========")
        print("Function name:", function_call.name)
        print("Arguments:", function_call.args)

        if function_call.name == "lookup_order_status":

            result = lookup_order_status(
                function_call.args["order_id"]
            )

            print("\n========== PYTHON TOOL RESULT ==========")
            print(result)

            tool_results.append(
                types.Part.from_function_response(
                    name=function_call.name,
                    response=result
                )
            )

        else:
            raise ValueError(
                f"Unknown function: {function_call.name}"
            )

    # Send tool result back to Gemini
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
    

    final_response = client.models.generate_content(
        model=MODEL,
        contents=[
            user_content,
            model_content,
            tool_content
        ],
        config=types.GenerateContentConfig(
            tools=[order_tool]
        )
    )

    # Display final answer
    print("\n========== FINAL AI RESPONSE ==========")
    print(final_response.text)


# =====================================
# 6. MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    print("======================================")
    print("       AI ORDER TRACKING AGENT")
    print("======================================")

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
