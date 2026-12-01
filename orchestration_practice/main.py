from orchestrator import orchestrator

while True:
    user_input = input("User: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    response = orchestrator(user_input)
    print(f"Assistant: {response}")