"""Telegram polling через прокси. OpenRouter — отдельный HTTPS-клиент."""
import asyncio
import logging
import os
import time
from collections import OrderedDict
from pathlib import Path

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.filters import Command
from aiogram.types import Message, BotCommand, LinkPreviewOptions
from dotenv import load_dotenv

from analyzer import FraudAnalyzer, format_result

router = Router()
router.message.filter(F.chat.type == 'private')
# Только ID и отметки времени в RAM; сообщения не сохраняются.
consent: set[int] = set()
last_request: OrderedDict[int, float] = OrderedDict()
slots = asyncio.Semaphore(4)
MAX_TEXT = 3000
INTRO = (
    '🛡 АнтиМошенник — учебный прототип.\n\n'
    'Пришлите текст подозрительного сообщения. Я оценю признаки риска и подскажу, что делать.\n\n'
    'По умолчанию анализ локальный. Чтобы включить ИИ, отправьте /ai. '
    'Тогда текст будет передан OpenRouter и поставщику выбранной модели. '
    'Часть номеров и ссылок маскируется, но это не полная анонимизация. '
    'Не отправляйте реальные пароли, коды, документы и персональные данные.\n'
    '/local — выключить ИИ. /help — справка.\n'
    'Бот не проверяет сайты и не гарантирует безопасность.'
)

@router.message(Command('start', 'help'))
async def start(message: Message):
    await message.answer(INTRO)

@router.message(Command('ai'))
async def enable_ai(message: Message):
    if message.from_user:
        consent.add(message.from_user.id)
    await message.answer('ИИ-анализ включён. Текст будет отправляться внешнему API. Удалите персональные данные перед отправкой. /local — отключить.')

@router.message(Command('local'))
async def disable_ai(message: Message):
    if message.from_user:
        consent.discard(message.from_user.id)
    await message.answer('Локальный режим включён: сообщения не передаются в LLM.')

@router.message(F.text.startswith('/'))
async def unknown_command(message: Message):
    await message.answer('Неизвестная команда. /help — справка.')

@router.message(F.text)
async def handle_text(message: Message, analyzer: FraudAnalyzer):
    if not message.from_user or not message.text:
        return
    text = message.text.strip()
    if not text or len(text) > MAX_TEXT:
        await message.answer(f'Пришлите от 1 до {MAX_TEXT} символов текста.')
        return
    uid = message.from_user.id
    now = time.monotonic()
    if now - last_request.get(uid, -100.0) < 8:
        await message.answer('Подождите несколько секунд перед новым запросом.')
        return
    last_request[uid] = now
    last_request.move_to_end(uid)
    if len(last_request) > 5000:
        last_request.popitem(last=False)
    if slots.locked():
        await message.answer('Бот занят. Попробуйте чуть позже.')
        return
    async with slots:
        await message.bot.send_chat_action(chat_id=message.chat.id, action='typing')
        result = await analyzer.analyze(text, use_llm=uid in consent)
        await message.answer(format_result(result), link_preview_options=LinkPreviewOptions(is_disabled=True))

@router.message()
async def unsupported(message: Message):
    await message.answer('Пока я анализирую только текст. Скопируйте сообщение вручную, удалив личные данные.')


def get_env(name: str, default: str = '') -> str:
    return os.getenv(name, default).strip()


async def main():
    load_dotenv(Path(__file__).with_name('.env'))
    token = get_env('BOT_TOKEN')
    api_key = get_env('OPENROUTER_API_KEY')
    proxy = get_env('TELEGRAM_PROXY')
    model = get_env('OPENROUTER_MODEL', 'openrouter/free')
    if not token or not api_key:
        raise SystemExit('Заполните BOT_TOKEN и OPENROUTER_API_KEY в .env')
    if proxy and not proxy.startswith(('socks5://', 'socks4://', 'http://')):
        raise SystemExit('TELEGRAM_PROXY должен быть SOCKS5/SOCKS4/HTTP, не VLESS или ссылкой подписки.')
    session = AiohttpSession(proxy=proxy or None)
    try:
        bot = Bot(token=token, session=session)
        # trust_env=False: не используем системные HTTP(S)_PROXY для OpenRouter.
        async with httpx.AsyncClient(timeout=25.0, trust_env=False) as client:
            analyzer = FraudAnalyzer(client, api_key, model)
            dp = Dispatcher()
            dp.include_router(router)
            await bot.delete_webhook(drop_pending_updates=False)
            await bot.set_my_commands([
                BotCommand(command='start', description='Начало работы'),
                BotCommand(command='ai', description='Включить анализ через ИИ'),
                BotCommand(command='local', description='Выключить ИИ'),
                BotCommand(command='help', description='Справка'),
            ])
            print('Бот запущен. Для остановки нажмите Ctrl+C.')
            await dp.start_polling(bot, analyzer=analyzer, close_bot_session=False)
    finally:
        await session.close()


if __name__ == '__main__':
    # Не включаем HTTP debug: URL Telegram API содержит токен.
    logging.basicConfig(level=logging.WARNING)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        # Не печатаем URL, ключи или тело пользовательских сообщений.
        print(f'Ошибка запуска: {type(exc).__name__}. Проверьте токен, прокси и сеть.')
        raise SystemExit(1) from None
