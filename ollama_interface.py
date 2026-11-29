from ollama import Client

if __name__ == '__main__':
    client = Client(host="http://localhost:11434")

    questions = [
        "What is the capital of France?",
        "What is 2 + 2?",
        "What is the highest mountain in the world?",
        "Who wrote Hamlet?",
        "What is the meaning of life?"
    ]

    for question in questions:
        response = client.chat(
            model="gemma3:4b",  # was "llama3:4b"
            messages=[{"role": "user", "content": question}],
        )
        print(f"Question: {question}\nAnswer: {response['message']['content']}\n")