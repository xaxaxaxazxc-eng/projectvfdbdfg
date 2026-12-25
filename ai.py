"""Работа с Gemini API: приоритизация дел, извлечение сроков и дробление на микрошаги."""

import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
MODEL_CANDIDATES = ("gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-flash-lite-latest")
logger = logging.getLogger(__name__)


class StepItem(BaseModel):
    """Один конкретный шаг задачи."""

    title: str = Field(description="Короткое понятное действие, с которого легко начать.")
    minutes: int = Field(description="Оценка времени на этот шаг в минутах (от 2 до 30).")


class PrioritizedTask(BaseModel):
    """Одна задача с приоритетом, сроком, длительностью и шагами."""

    title: str = Field(description="Аккуратная и понятная формулировка задачи.")
    deadline_label: str = Field(
        description="Срок из текста: 'Сегодня', 'Завтра', дата вроде '23 декабря' или 'Без срока'."
    )
    estimated_minutes: int = Field(description="Общая оценка времени на задачу в минутах (5..180).")
    priority_rank: int = Field(description="Порядковый номер приоритета: 1 — самая важная сейчас.")
    why_selected: str = Field(
        description="Одно короткое предложение на русском, почему эта задача стоит на этом месте (например: 'Выбрана, потому что срок ближе всего и она важнее остальных.')."
    )
    steps: list[StepItem] = Field(
        description="От 3 до 4 конкретных шагов. Первый шаг — самый лёгкий и короткий (3–7 минут)."
    )


class PrioritizationResult(BaseModel):
    """Список отсортированных по приоритету задач."""

    tasks: list[PrioritizedTask]


class ShrunkStep(BaseModel):
    """Ещё более маленький и лёгкий первый шаг."""

    title: str = Field(description="Максимально простое микродействие на 1–3 минуты без барьера старта.")
    minutes: int = Field(description="Время в минутах (1..3).")


class SingleParsedTask(BaseModel):
    """Одна задача, разобранная из короткой пользовательской строки."""

    title: str = Field(description="Суть задачи без служебных слов про срок/время.")
    deadline_label: str = Field(
        description="Срок: 'Сегодня', 'Завтра', день недели/дата (например 'Пятница' или '23 декабря') или 'Без срока'."
    )
    estimated_minutes: int = Field(description="Оценка времени в минутах (5..120).")
    why_selected: str = Field(description="Короткая причина важности в 1 предложение.")
    steps: list[StepItem] = Field(description="3 конкретных шага выполнения.")


def get_api_key() -> str:
    """Читает ключ Gemini из файла .env или переменных окружения."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key and "вставь" not in key.lower():
        return key
    return ""


def _is_fallback_eligible(err: Exception) -> bool:
    """Определяет сбои сети, перегрузку серверов или блокировку региона, когда нужен локальный запас."""
    msg = str(err).lower()
    if "api_key_invalid" in msg or "api key not valid" in msg:
        return False
    markers = (
        "503", "unavailable", "high demand", "overloaded",
        "500", "502", "504", "429", "resource_exhausted", "quota",
        "timeout", "timed out", "getaddrinfo", "connect", "connection",
        "location is not supported", "failed_precondition", "400",
    )
    return any(m in msg for m in markers)


def _generate_structured(api_key: str, system_prompt: str, user_prompt: str, schema: type[BaseModel]):
    """Вызывает Gemini со строгой Pydantic-схемой, повторами при 503 и сменой модели."""
    clients = (
        [genai.Client(vertexai=True, api_key=api_key), genai.Client(api_key=api_key)]
        if api_key.startswith("AQ.")
        else [genai.Client(api_key=api_key)]
    )

    last_error: Exception | None = None
    for idx, client in enumerate(clients):
        switch_client = False
        for model_name in MODEL_CANDIDATES:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            response_mime_type="application/json",
                            response_schema=schema,
                            temperature=0.25,
                        ),
                    )
                    if response.parsed is not None:
                        return response.parsed
                    return schema.model_validate_json(response.text)
                except Exception as err:
                    last_error = err
                    msg = str(err)
                    if "404" in msg or "NOT_FOUND" in msg:
                        break
                    if _is_fallback_eligible(err) and "400" not in msg and "failed_precondition" not in msg and "location" not in msg:
                        if attempt == 0:
                            time.sleep(0.8)
                            continue
                        break
                    if idx == 0 and len(clients) > 1 and (
                        "API_KEY_INVALID" in msg or "401" in msg or "403" in msg
                    ):
                        switch_client = True
                        break
                    logger.warning("Gemini error on model %s: %s", model_name, err)
                    raise
            if switch_client:
                break
    assert last_error is not None
    raise last_error


def _today_context() -> str:
    """Возвращает текущую дату на русском для точного разбора 'завтра' и дат."""
    months = (
        "января", "февраля", "марта", "апреля", "мая", "июня",
        "июля", "августа", "сентября", "октября", "ноября", "декабря",
    )
    days = ("Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье")
    now = datetime.now()
    return f"{days[now.weekday()]}, {now.day} {months[now.month - 1]} {now.year}"


MONTH_STEMS = (
    ("январ", 1, "января"),
    ("феврал", 2, "февраля"),
    ("март", 3, "марта"),
    ("апрел", 4, "апреля"),
    ("ма", 5, "мая"),
    ("июн", 6, "июня"),
    ("июл", 7, "июля"),
    ("август", 8, "августа"),
    ("сентябр", 9, "сентября"),
    ("октябр", 10, "октября"),
    ("ноябр", 11, "ноября"),
    ("декабр", 12, "декабря"),
)

WEEKDAYS_RU = (
    ("понедельник", "Понедельник"),
    ("вторник", "Вторник"),
    ("сред", "Среда"),
    ("четверг", "Четверг"),
    ("пятниц", "Пятница"),
    ("суббот", "Суббота"),
    ("воскресен", "Воскресенье"),
)


def _score_calendar_date(day: int, month: int) -> tuple[str, int]:
    """Переводит число и месяц в человеческую метку срока и балл срочности."""
    today = datetime.now().date()
    year = today.year
    if month < today.month and (today.month - month) >= 6:
        year += 1
    try:
        target = datetime(year, month, day).date()
    except ValueError:
        return "Без срока", 0

    delta = (target - today).days
    month_name = MONTH_STEMS[month - 1][2]
    if delta == 0:
        return "Сегодня", 100
    if delta == 1:
        return "Завтра", 85
    if delta == 2:
        return "Послезавтра", 75
    if 2 < delta <= 7:
        return f"{day} {month_name}", 75 - delta * 3
    if 7 < delta <= 31:
        return f"{day} {month_name}", 40
    if delta < 0:
        return f"{day} {month_name}", 65
    return f"{day} {month_name}", 15


def _extract_deadline_and_score(text: str) -> tuple[str, int]:
    """Вытаскивает срок из русского текста (даты, относительные дни, дни недели)."""
    low = text.lower()

    if "послезавтра" in low:
        return "Послезавтра", 75
    if "завтра" in low:
        return "Завтра", 85
    if "сегодня" in low:
        return "Сегодня", 100

    # Ищем явные даты вида "к 12 января", "25 декабря" (приоритет у даты после 'к'/'до')
    date_matches = list(
        re.finditer(
            r"(?:(?P<prep>к|до)\s+)?(?P<day>\d{1,2})\s+(?P<mon>январ[яь]|феврал[яь]|март[а]?|апрел[яь]|ма[яй]|июн[яь]|июл[яь]|август[а]?|сентябр[яь]|октябр[яь]|ноябр[яь]|декабр[яь])",
            low,
        )
    )
    if date_matches:
        chosen = next((m for m in date_matches if m.group("prep")), date_matches[0])
        day = int(chosen.group("day"))
        mon_word = chosen.group("mon")
        month = next((m_num for stem, m_num, _ in MONTH_STEMS if mon_word.startswith(stem)), 0)
        if month:
            return _score_calendar_date(day, month)

    # Числовые даты вида 25.12 или 12.01
    num_match = re.search(r"(?<!\d)(\d{1,2})\.(\d{1,2})(?:\.\d{2,4})?(?!\d)", low)
    if num_match:
        return _score_calendar_date(int(num_match.group(1)), int(num_match.group(2)))

    days_match = re.search(r"через\s+(\d+)\s+дн", low)
    if days_match:
        n = int(days_match.group(1))
        return f"Через {n} дн.", max(15, 85 - n * 10)

    for stem, label in WEEKDAYS_RU:
        if stem in low:
            return label, 50

    if "после нового года" in low or "в новом году" in low:
        return "После Нового года", 8
    if "до зачёт" in low or "до зачет" in low or "к зачёт" in low or "к зачет" in low:
        return "До зачёта", 35
    if "комисси" in low:
        return "К комиссии", 55

    return "Без срока", 0


def _estimate_minutes_smart(text: str) -> int:
    """Оценивает длительность задачи в минутах по тексту и смыслу."""
    low = text.lower()
    min_match = re.search(r"(\d+)\s*мин", low)
    hr_match = re.search(r"(\d+(?:[.,]\d+)?)\s*ч", low)
    if min_match:
        return max(5, min(180, int(min_match.group(1))))
    if hr_match:
        hrs = float(hr_match.group(1).replace(",", "."))
        return max(15, min(180, int(round(hrs * 60))))

    if any(w in low for w in ("контрольн", "экзамен", "курсов", "диплом", "проект")):
        return 60
    if any(w in low for w in ("подготов", "разобрат", "изучит", "лаб", "билет", "математик")):
        return 45
    if any(w in low for w in ("прибр", "убр", "уборк")):
        return 30
    if any(w in low for w in ("купить", "позвон", "напис", "ответ", "запис")):
        return 15
    return 25


def _build_smart_steps(title: str, minutes: int, is_hard: bool = False) -> list[dict]:
    """Строит 3 понятных шага для задачи с учётом сложности старта."""
    first_min = 3 if is_hard else 5
    main_min = max(10, minutes - first_min - 5)
    first_title = (
        f"Открыть материалы по «{title}» и сделать только первые 3 минуты"
        if is_hard
        else f"Открыть всё нужное для задачи «{title}»"
    )
    return [
        {"title": first_title, "minutes": first_min},
        {"title": "Выполнить основную часть без отвлечений", "minutes": main_min},
        {"title": "Проверить результат и зафиксировать итог", "minutes": 5},
    ]


STOP_WORDS = {
    "январ", "феврал", "март", "апрел", "июн", "июл", "август",
    "сентябр", "октябр", "ноябр", "декабр", "сегодн", "завтр",
}


def _keyword_hits(text: str, reference: str) -> int:
    """Считает совпадения значимых слов (с учётом русских окончаний) между задачей и полем."""
    words = re.findall(r"[а-яёa-z0-9]{4,}", reference.lower())
    low = text.lower()
    hits = 0
    for w in words:
        stem = w[:-2] if len(w) >= 6 else w[:-1]
        if any(w.startswith(sw) for sw in STOP_WORDS):
            continue
        if stem in low:
            hits += 1
    return hits


def _fallback_prioritize_tasks(
    raw_tasks: str,
    urgent_text: str,
    important_text: str,
    hard_text: str,
) -> list[dict]:
    """Умный локальный планировщик: извлекает даты, связывает с 'что горит' и ранжирует."""
    lines = [
        line.strip().lstrip("-•*").strip()
        for line in raw_tasks.splitlines()
        if line.strip().lstrip("-•*").strip()
    ]
    if not lines:
        lines = [raw_tasks.strip()]

    context_chunks = [
        chunk.strip()
        for chunk in re.split(r"[\n,;]+", f"{urgent_text}\n{important_text}")
        if chunk.strip()
    ]
    urgent_context = urgent_text
    # Если слово из 'Что горит' уточнено в 'Что важно' (например 'комиссия' -> 'комиссия по введению 25 декабря')
    for chunk in context_chunks:
        if _keyword_hits(chunk, urgent_text) > 0:
            urgent_context = f"{urgent_context} {chunk}"

    scored = []
    for idx, line in enumerate(lines):
        parsed = _fallback_parse_task(line)
        deadline_label, date_score = _extract_deadline_and_score(line)

        # Если срок не указан прямо в строке, ищем его в совпадающем фрагменте 'Что горит / Что важно'
        if deadline_label == "Без срока":
            for chunk in context_chunks:
                if _keyword_hits(line, chunk) > 0:
                    c_dl, c_score = _extract_deadline_and_score(chunk)
                    if c_dl != "Без срока":
                        deadline_label, date_score = c_dl, c_score
                        break

        urgent_hits = _keyword_hits(line, urgent_context)
        important_hits = _keyword_hits(line, important_text)
        hard_hits = _keyword_hits(line, hard_text)

        parsed["deadline_label"] = deadline_label
        parsed["steps"] = _build_smart_steps(
            parsed["title"], parsed["estimated_minutes"], is_hard=hard_hits > 0
        )

        score = date_score + urgent_hits * 40 + important_hits * 20

        reason_parts = []
        if urgent_hits > 0:
            reason_parts.append("указана среди срочных")
        if deadline_label != "Без срока" and date_score >= 40:
            reason_parts.append(f"срок: {deadline_label.lower()}")
        if important_hits > 0:
            reason_parts.append("отмечена как важная")
        if hard_hits > 0:
            reason_parts.append("разбита на мягкий старт")

        parsed["why_selected"] = (
            f"Выбрана, потому что {', '.join(reason_parts)}."
            if reason_parts
            else "Включена в план по порядку списка."
        )
        scored.append((score, -idx, parsed))

    scored.sort(reverse=True)
    result = []
    for rank, (_, _, item) in enumerate(scored, start=1):
        item["priority_rank"] = rank
        result.append(item)
    return result


def _fallback_shrink_step(task_title: str) -> dict:
    """Резервное уменьшение первого шага до 2 минут без обращения к сети."""
    return {
        "title": f"Просто открой нужное окно или тетрадь для «{task_title}» и поработай 2 минуты",
        "minutes": 2,
    }


def prioritize_tasks(
    raw_tasks: str,
    urgent_text: str,
    important_text: str,
    hard_text: str,
) -> list[dict]:
    """ИИ-точка 1 и 2: разбирает сырой список, сроки, приоритеты, объяснение и шаги."""
    api_key = get_api_key()
    if not api_key:
        return _fallback_prioritize_tasks(raw_tasks, urgent_text, important_text, hard_text)

    system_prompt = (
        "Ты — спокойный и точный планировщик фокуса. Твоя задача — разобрать сырой список дел, "
        "учесть то, что горит, что важно и с чем тяжело начать, расставить честные приоритеты "
        "(1 — главная задача на сейчас), вытащить из текста сроки и оценить длительность.\n"
        "Правила:\n"
        "- Не придумывай лишних дел, работай только с тем, что написал пользователь.\n"
        "- Для задачи, с которой тяжело начать (или для самой первой задачи), сделай первый шаг "
        "особенно маленьким и лёгким (3–5 минут), чтобы снять страх старта.\n"
        "- Строка why_selected у задачи №1 должна чётко объяснять выбор в 1 предложение "
        "(например: 'Выбрана, потому что срок ближе всего и она важнее остальных.').\n"
        "- Пиши строго по-русски, без смайликов и лишней воды."
    )
    user_prompt = (
        f"Сегодня: {_today_context()}\n\n"
        f"Сырой список дел:\n{raw_tasks.strip()}\n\n"
        f"Что горит: {urgent_text.strip() or 'не указано'}\n"
        f"Что важно: {important_text.strip() or 'не указано'}\n"
        f"С чем тяжело начать: {hard_text.strip() or 'не указано'}"
    )
    try:
        result: PrioritizationResult = _generate_structured(
            api_key, system_prompt, user_prompt, PrioritizationResult
        )
        ordered = sorted(result.tasks, key=lambda t: t.priority_rank)
        return [t.model_dump() for t in ordered]
    except Exception as err:
        if _is_fallback_eligible(err):
            logger.warning("Gemini unavailable (%s), using local prioritization fallback.", err)
            return _fallback_prioritize_tasks(raw_tasks, urgent_text, important_text, hard_text)
        raise


def shrink_first_step(task_title: str, current_step: str) -> dict:
    """ИИ-точка 3: делает первый шаг ещё меньше (на 1–3 минуты), если начать всё равно тяжело."""
    api_key = get_api_key()
    if not api_key:
        return _fallback_shrink_step(task_title)

    system_prompt = (
        "Человеку тяжело приступить к задаче. Предложи ОДИН микрошаг буквально на 1–3 минуты — "
        "предельно простой, без усилий и без страха (например: открыть файл, прочитать первый абзац, "
        "создать заголовок). Пиши по-русски, коротко, без смайликов."
    )
    user_prompt = (
        f"Задача: {task_title}\n"
        f"Текущий первый шаг (всё равно тяжело): {current_step}"
    )
    try:
        result: ShrunkStep = _generate_structured(api_key, system_prompt, user_prompt, ShrunkStep)
        return result.model_dump()
    except Exception as err:
        if _is_fallback_eligible(err):
            logger.warning("Gemini unavailable (%s), using local shrink fallback.", err)
            return _fallback_shrink_step(task_title)
        raise


def _fallback_parse_task(raw_line: str) -> dict:
    """Резервный разбор срока и минут без интернета по русским датам и ключевым словам."""
    text = raw_line.strip().rstrip(",;.")
    deadline, _ = _extract_deadline_and_score(text)
    minutes = _estimate_minutes_smart(text)

    return {
        "title": text,
        "deadline_label": deadline,
        "estimated_minutes": minutes,
        "why_selected": "Добавлена в список задач.",
        "steps": _build_smart_steps(text, minutes, is_hard=False),
    }


def parse_single_task(raw_line: str) -> dict:
    """ИИ-точка 4: вытаскивает из короткой строки название, срок, минуты и шаги."""
    api_key = get_api_key()
    if not api_key:
        return _fallback_parse_task(raw_line)

    system_prompt = (
        "Вытащи из одной строки задачи: краткое название (без слов про срок/длительность, "
        "если их можно перенести в поля), срок ('Сегодня', 'Завтра', день/дата или 'Без срока'), "
        "длительность в минутах и 3 коротких шага. Пиши по-русски, без смайликов."
    )
    user_prompt = f"Сегодня: {_today_context()}\nЗадача: {raw_line.strip()}"
    try:
        parsed: SingleParsedTask = _generate_structured(
            api_key, system_prompt, user_prompt, SingleParsedTask
        )
        return parsed.model_dump()
    except Exception:
        return _fallback_parse_task(raw_line)


def format_error(error: Exception) -> str:
    """Переводит ошибки сети и API в понятный текст на русском без технических JSON-данных."""
    text = str(error)
    lowered = text.lower()
    if "api_key_invalid" in lowered or "api key not valid" in lowered:
        return "Ключ Gemini не подошёл. Проверь значение GEMINI_API_KEY в файле .env."
    if "location is not supported" in lowered or "failed_precondition" in lowered:
        return "Google Gemini заблокирован по региону — включи VPN для работы нейросети."
    if "429" in text or "resource_exhausted" in lowered or "quota" in lowered:
        return "Превышен бесплатный лимит запросов. Подожди минуту и попробуй снова."
    if "503" in text or "unavailable" in lowered or "high demand" in lowered:
        return "Серверы Google сейчас перегружены. Попробуй повторить запрос через пару секунд."
    if "getaddrinfo" in lowered or "connect" in lowered or "timeout" in lowered:
        return "Нет соединения с интернетом. Сохранённые задачи и фокус-таймер работают оффлайн."
    return "Не удалось выполнить запрос к Gemini. Попробуй ещё раз чуть позже."
