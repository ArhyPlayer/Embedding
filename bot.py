"""
Умный Telegram‑бот‑помощник с долговременной памятью на Pinecone.

Бот:
- принимает сообщения от пользователя;
- достаёт из Pinecone топ‑10 наиболее похожих "воспоминаний" с помощью функции SearchVectors;
- использует эти воспоминания как контекст для LLM‑ответа;
- сохраняет новые воспоминания в Pinecone после каждого диалога.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI
import telebot  # pyTelegramBotAPI

from pine import PineconeVectorClient


load_dotenv()


# --- Конфигурация Pinecone и OpenAI ---

# Имя индекса, модели и т.п. берём из .env (с разумными значениям по умолчанию)
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "assistant-memories-index")
DIMENSION = 1536  # должна совпадать с размерностью эмбеддингов
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-5-mini")


openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    # при необходимости можно изменить/убрать base_url для другого провайдера
    base_url="https://api.proxyapi.ru/openai/v1",
)

pinecone_client = PineconeVectorClient.from_env(
    index_name=INDEX_NAME,
    dimension=DIMENSION,
)


def build_embedding(text: str) -> List[float]:
    """
    Построить эмбеддинг для заданного текста.

    Параметры
    ---------
    text : str
        Текст, для которого нужно получить векторное представление.

    Возвращает
    ----------
    list[float]
        Список чисел (эмбеддинг) длины DIMENSION.
    """
    response = openai_client.embeddings.create(
        input=text,
        model=EMBEDDING_MODEL,
    )
    return response.data[0].embedding


def SearchVectors(
    query_text: str,
    top_k: int = 10,
    user_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Найти в Pinecone топ‑K "воспоминаний", похожих на текст запроса.

    Параметры
    ---------
    query_text : str
        Текст запроса (обычно последнее сообщение пользователя).
    top_k : int, optional
        Сколько ближайших воспоминаний вернуть. По умолчанию ``10``.
    user_id : int, optional
        Идентификатор пользователя Telegram. Если указан, поиск
        ограничивается воспоминаниями конкретного пользователя.

    Возвращает
    ----------
    list[dict]
        Список словарей с полями:

        - ``id`` — идентификатор вектора;
        - ``score`` — близость (чем больше, тем ближе);
        - ``metadata`` — метаданные, включая исходный текст воспоминания.
    """
    query_embedding = build_embedding(query_text)

    # Фильтр по пользователю: хотим видеть и личные воспоминания, и "глобальные" записи,
    # такие как заранее загруженные данные про сорта яблок (source = "apple_varieties").
    flt: Optional[Dict[str, Any]] = None
    if user_id is not None:
        flt = {
            "$or": [
                {"user_id": str(user_id)},
                {"source": "apple_varieties"},
            ]
        }

    result = pinecone_client.query(
        vector=query_embedding,
        top_k=top_k,
        filter=flt,
        include_values=False,
        include_metadata=True,
    )

    matches = getattr(result, "matches", None)
    if matches is None and isinstance(result, dict):
        matches = result.get("matches", [])

    normalized: List[Dict[str, Any]] = []
    for m in matches or []:
        # поддержка как объектного, так и словарного формата ответа
        if isinstance(m, dict):
            mid = m.get("id")
            score = m.get("score")
            metadata = m.get("metadata", {}) or {}
        else:
            mid = getattr(m, "id", None)
            score = getattr(m, "score", None)
            metadata = getattr(m, "metadata", {}) or {}

        normalized.append(
            {
                "id": mid,
                "score": score,
                "metadata": metadata,
            }
        )

    return normalized


def store_memory(
    user_id: int,
    text: str,
    role: str = "user",
    namespace: Optional[str] = None,
) -> None:
    """
    Сохранить новое "воспоминание" в Pinecone.

    Параметры
    ---------
    user_id : int
        Telegram‑ID пользователя.
    text : str
        Текст сообщения или ответа, который нужно запомнить.
    role : str, optional
        Роль автора текста (``"user"`` или ``"assistant"``). По умолчанию ``"user"``.
    namespace : str, optional
        Пространство имён в индексе Pinecone. По умолчанию используется namespace по умолчанию.
    """
    embedding = build_embedding(text)

    vector_id = f"{user_id}-{role}-{int(time.time() * 1000)}"
    metadata = {
        "user_id": str(user_id),
        "role": role,
        "text": text,
        "timestamp_ms": int(time.time() * 1000),
    }

    pinecone_client.upsert_vector(
        vector_id=vector_id,
        values=embedding,
        metadata=metadata,
        namespace=namespace,
    )


def build_assistant_reply(
    user_text: str,
    memories: List[Dict[str, Any]],
) -> str:
    """
    Построить ответ ассистента с учётом найденных воспоминаний.

    Параметры
    ---------
    user_text : str
        Последнее сообщение пользователя.
    memories : list[dict]
        Список воспоминаний, полученных из SearchVectors.

    Возвращает
    ----------
    str
        Финальный текст ответа бота.
    """
    # Собираем контекст из воспоминаний
    memory_texts: List[str] = []
    for m in memories:
        md = m.get("metadata") or {}
        txt = md.get("text")
        if txt:
            score = m.get("score")
            memory_texts.append(f"- (score={score}) {txt}")

    memory_block = "\n".join(memory_texts) if memory_texts else "Нет сохранённых воспоминаний."

    system_prompt = (
        "Ты дружелюбный и краткий помощник. "
        "У тебя есть долговременная память в виде списка воспоминаний.\n\n"
        "Перед ответом внимательно изучи воспоминания и используй их, "
        "если они действительно помогают ответить лучше. "
        "Если воспоминания не релевантны, отвечай как обычно."
    )

    memories_prompt = (
        "Вот список твоих актуальных воспоминаний (топ‑10 по похожести):\n"
        f"{memory_block}"
    )

    completion = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "system", "content": memories_prompt},
            {"role": "user", "content": user_text},
        ],
    )

    return completion.choices[0].message.content.strip()


# --- Telegram‑бот ---

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_TOKEN:
    raise RuntimeError(
        "Не задан TELEGRAM_BOT_TOKEN. Укажите его в .env или переменных окружения."
    )

bot = telebot.TeleBot(TELEGRAM_TOKEN)


@bot.message_handler(commands=["start", "help"])
def handle_start(message: telebot.types.Message) -> None:
    """
    Обработчик команд /start и /help.

    Показывает краткую справку по возможностям бота.
    """
    text = (
        "Привет! Я умный помощник с памятью.\n\n"
        "Я запоминаю полезные факты и контекст из наших диалогов, "
        "сохраняю их в векторную базу Pinecone и перед каждым ответом "
        "ищу по памяти топ‑10 наиболее подходящих воспоминаний.\n\n"
        "Просто напиши мне любой вопрос или заметку."
    )
    bot.reply_to(message, text)


@bot.message_handler(content_types=["text"])
def handle_text(message: telebot.types.Message) -> None:
    """
    Основной обработчик текстовых сообщений.

    Логика:
    1. Ищем релевантные воспоминания через SearchVectors;
    2. Строим ответ ассистента с учётом памяти;
    3. Отправляем ответ пользователю;
    4. Сохраняем в память и сообщение пользователя, и ответ ассистента.
    """
    user_id = message.from_user.id
    user_text = message.text or ""

    # 1. Поиск воспоминаний
    memories = SearchVectors(
        query_text=user_text,
        top_k=10,
        user_id=user_id,
    )

    # 2. Строим ответ
    assistant_reply = build_assistant_reply(user_text, memories)

    # 3. Отправляем пользователю
    bot.reply_to(message, assistant_reply)

    # 4. Сохраняем в память
    try:
        store_memory(user_id=user_id, text=user_text, role="user")
        store_memory(user_id=user_id, text=assistant_reply, role="assistant")
    except Exception as exc:  # не ломаем бота из‑за проблем с памятью
        print(f"Ошибка при сохранении воспоминаний: {exc}")


if __name__ == "__main__":
    print("Бот запущен. Ожидание сообщений...")
    bot.infinity_polling(skip_pending=True)

