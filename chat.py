import os
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = (
    "Ты — полезный ассистент. "
    "Когда пользователь спрашивает про текущее время, "
    "используй функцию get_current_time."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Возвращает текущую дату и время",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
]

AVAILABLE_FUNCTIONS = {
    "get_current_time": lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}


def chat(messages: list) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
    )

    message = response.choices[0].message
    messages.append(message)

    if message.tool_calls:
        for tool_call in message.tool_calls:
            fn_name = tool_call.function.name
            fn = AVAILABLE_FUNCTIONS.get(fn_name)

            if fn is None:
                result = f"Функция {fn_name} не найдена"
            else:
                result = fn()

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

        second = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        reply = second.choices[0].message
        messages.append(reply)
        return reply.content

    return message.content


def main():
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Чат-бот запущен. Введите 'выход' или 'exit' для завершения.\n")

    while True:
        try:
            user_input = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДо свидания!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("выход", "exit", "quit"):
            print("До свидания!")
            break

        messages.append({"role": "user", "content": user_input})

        try:
            answer = chat(messages)
            print(f"Бот: {answer}\n")
        except Exception as e:
            print(f"Ошибка: {e}\n")
            messages.pop()


if __name__ == "__main__":
    main()
