"""
Mini Claude on Telegram.
Chat with Claude Opus 5.5 (medium effort, via OpenRouter) from your phone.

Commands:
  /start  - say hi (also shows your Telegram user ID)
  /reset  - forget the conversation and start fresh
"""

import base64
import logging
import os
from collections import defaultdict

from openai import AsyncOpenAI
from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
# Comma-separated Telegram user IDs allowed to use the bot (stops randoms spending your credits)
ALLOWED_USER_IDS = {
    int(x) for x in os.getenv("ALLOWED_USER_IDS", "").replace(" ", "").split(",") if x
}

MODEL = os.getenv("MODEL", "anthropic/claude-opus-5.5")
EFFORT = "medium"
MAX_TOKENS = 8000  # thinking budget comes out of this on OpenRouter
MAX_HISTORY = 30  # messages kept per chat (user + assistant)
TELEGRAM_LIMIT = 4096  # max characters per Telegram message

SYSTEM_PROMPT = (
    "You are a helpful, friendly AI assistant chatting over Telegram on the user's phone. "
    "Keep answers concise and easy to read on a small screen. "
    "Use plain text; avoid heavy markdown like tables or headers."
)

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("bot")

client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
histories: dict[int, list[dict]] = defaultdict(list)


def allowed(update: Update) -> bool:
    if not ALLOWED_USER_IDS:
        return True  # no allowlist set: open to anyone (not recommended)
    return update.effective_user is not None and update.effective_user.id in ALLOWED_USER_IDS


def split_text(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    if text:
        chunks.append(text)
    return chunks


async def ask_claude(chat_id: int, user_content) -> str:
    history = histories[chat_id]
    history.append({"role": "user", "content": user_content})

    response = await client.chat.completions.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
        extra_body={"reasoning": {"effort": EFFORT, "exclude": True}},
    )
    reply = (response.choices[0].message.content or "").strip() or "(no reply)"

    history.append({"role": "assistant", "content": reply})
    # Trim old messages; keep it starting on a user turn
    if len(history) > MAX_HISTORY:
        del history[: len(history) - MAX_HISTORY]
        while history and history[0]["role"] != "user":
            history.pop(0)
    return reply


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    uid = update.effective_user.id
    if not allowed(update):
        await update.message.reply_text(f"Sorry, this bot is private. (Your user ID: {uid})")
        return
    await update.message.reply_text(
        f"Hey! I'm your mini Claude. Just send me a message or a photo.\n"
        f"/reset to start a new chat.\n\nYour user ID: {uid}"
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not allowed(update):
        return
    histories.pop(update.effective_chat.id, None)
    await update.message.reply_text("Fresh start 🧹")


async def reply_with_claude(update: Update, context: ContextTypes.DEFAULT_TYPE, content) -> None:
    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
    try:
        reply = await ask_claude(chat_id, content)
    except Exception as e:
        log.exception("OpenRouter API error")
        # Remove the user turn that failed so history stays valid
        if histories[chat_id] and histories[chat_id][-1]["role"] == "user":
            histories[chat_id].pop()
        await update.message.reply_text(f"Something went wrong: {e}")
        return
    for chunk in split_text(reply):
        await update.message.reply_text(chunk)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not allowed(update):
        return
    await reply_with_claude(update, context, update.message.text)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not allowed(update):
        return
    photo = update.message.photo[-1]  # biggest size
    file = await photo.get_file()
    data = bytes(await file.download_as_bytearray())
    content = [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()},
        },
        {"type": "text", "text": update.message.caption or "What's in this image?"},
    ]
    await reply_with_claude(update, context, content)


def main() -> None:
    if not ALLOWED_USER_IDS:
        log.warning("ALLOWED_USER_IDS is empty - anyone who finds your bot can use your API credits!")
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    log.info("Bot running. Press Ctrl+C to stop.")
    app.run_polling()


if __name__ == "__main__":
    main()
