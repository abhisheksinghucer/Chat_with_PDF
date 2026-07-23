from services.chat_service import chat

while True:

    query = input("\n😎You: ")

    if query.lower()=="exit":
        break

    answer = chat(query)

    print("\n🖲️AI:",answer)