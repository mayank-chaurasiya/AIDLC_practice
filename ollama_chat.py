import json
import os
import sys
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number."},
                    "b": {"type": "number", "description": "Second number."},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "subtract",
            "description": "Subtract the second number from the first number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number."},
                    "b": {"type": "number", "description": "Second number."},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number."},
                    "b": {"type": "number", "description": "Second number."},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "divide",
            "description": "Divide the first number by the second number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "Dividend."},
                    "b": {"type": "number", "description": "Divisor."},
                },
                "required": ["a", "b"],
            },
        },
    },
]


def execute_tool(name, arguments):
    if not isinstance(arguments, dict):
        return "Error: invalid tool arguments."

    a = arguments.get("a")
    b = arguments.get("b")
    if (
        isinstance(a, bool)
        or isinstance(b, bool)
        or not isinstance(a, (int, float))
        or not isinstance(b, (int, float))
    ):
        return "Error: a and b must be numbers."

    if name == "add":
        return str(a + b)
    if name == "subtract":
        return str(a - b)
    if name == "multiply":
        return str(a * b)
    if name == "divide":
        if b == 0:
            return "Error: division by zero."
        return str(a / b)
    return f"Error: unknown tool '{name}'."


def chat(messages):
    payload = json.dumps({
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS,
        "stream": False,
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def get_assistant_reply(history):
    for _ in range(5):
        result = chat(history)
        message = result["message"]
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            return message.get("content", "")

        history.append(message)
        for tool_call in tool_calls:
            function = tool_call.get("function", {})
            name = function.get("name")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}

            history.append({
                "role": "tool",
                "tool_name": name,
                "content": execute_tool(name, arguments),
            })

    return "Error: tool call limit reached."


def main():
    history = []
    print(f"Chatting with {MODEL}. Enter 'exit' or 'quit' to stop.")

    while True:
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_message:
            continue
        if user_message.lower() in {"exit", "quit"}:
            break

        turn_start = len(history)
        history.append({"role": "user", "content": user_message})

        try:
            assistant_message = get_assistant_reply(history)
        except (urllib.error.URLError, TimeoutError):
            print("Error: Ollama is not reachable. Start Ollama and try again.")
            del history[turn_start:]
            continue
        except urllib.error.HTTPError as error:
            print(f"Error: Ollama returned HTTP {error.code}. Is model '{MODEL}' installed?")
            del history[turn_start:]
            continue
        except (KeyError, json.JSONDecodeError) as error:
            print(f"Error: unexpected Ollama response: {error}")
            del history[turn_start:]
            continue

        history.append({"role": "assistant", "content": assistant_message})
        print(f"Ollama: {assistant_message}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
