# Telegram ассистент с памятью на Pinecone

Проект содержит простой пример умного Telegram‑бота, который:

- сохраняет историю общения и полезные факты в векторную базу Pinecone;
- перед каждым ответом ищет в Pinecone топ‑10 самых подходящих "воспоминаний";
- использует найденные воспоминания как контекст для генерации ответа через OpenAI‑совместимую модель.

Основной стек: **Python**, **pyTelegramBotAPI**, **Pinecone**, **OpenAI embeddings / chat**.

## Структура проекта

```text
Embedding/
├── bot.py          # Telegram‑бот с handlers и логикой работы с памятью
├── pine.py         # Клиент PineconeVectorClient для работы с векторной БД
├── apples.py       # Заполнение индекса embedding-test данными про сорта яблок
├── requirements.txt# Зависимости проекта
├── env-example     # Пример файла с переменными окружения
├── .env            # Локальные переменные окружения (не коммитится)
├── .gitignore      # Игнорируемые файлы/папки (venv, __pycache__, .env и т.д.)
└── README.md       # Документация проекта
```

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows PowerShell
pip install -r requirements.txt
```

## Настройка окружения

Создайте файл `.env` на основе `env-example` и заполните значения:

- `TELEGRAM_BOT_TOKEN` — токен вашего Telegram‑бота;
- `OPENAI_API_KEY` — ключ к OpenAI‑совместимому API;
- `PINECONE_API_KEY` — ключ к Pinecone;
- `PINECONE_INDEX_NAME` — имя индекса (например, `embedding-test`);
- `EMBEDDING_MODEL` — модель для эмбеддингов (по умолчанию `text-embedding-3-small`);
- `CHAT_MODEL` — модель чата (например, `gpt-5-mini`).

## Заполнение индекса знаниями про яблоки

Один раз запустите:

```bash
python apples.py
```

Скрипт создаст (или использует существующий) индекс `embedding-test` и загрузит в него векторы с описаниями разных сортов яблок.

## Запуск бота

После настройки `.env` и заполнения индекса запустите бота:

```bash
python bot.py
```

Далее откройте ваш Telegram‑бот и начните диалог. Например, попробуйте спросить:

- «Расскажи про сорт яблок Симиренко»
- «Посоветуй сладкое яблоко для перекуса»

