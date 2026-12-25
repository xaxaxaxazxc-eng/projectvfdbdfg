"""Лёгкий локальный сервер для Умного планировщика фокуса."""

import logging
import socket
from datetime import datetime
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

import ai
import db

BASE_DIR = Path(__file__).parent
UI_FILE = BASE_DIR / "ui" / "index.html"
LOG_FILE = BASE_DIR / "server.log"


def format_today_ru() -> str:
    """Возвращает текущую дату в формате 'Суббота, 19 декабря'."""
    days = ("Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье")
    months = (
        "января", "февраля", "марта", "апреля", "мая", "июня",
        "июля", "августа", "сентября", "октября", "ноября", "декабря",
    )
    now = datetime.now()
    return f"{days[now.weekday()]}, {now.day} {months[now.month - 1]}"


def build_state_payload() -> dict:
    """Собирает полное текущее состояние приложения из локальной базы."""
    return {
        "today_label": format_today_ru(),
        "tasks": db.get_all_tasks(),
        "stats": db.get_today_stats(),
        "draft": db.get_form_draft(),
        "has_api_key": bool(ai.get_api_key()),
    }


async def homepage(_request: Request) -> FileResponse:
    """Отдаёт главную HTML-страницу приложения."""
    return FileResponse(UI_FILE)


async def get_state(_request: Request) -> JSONResponse:
    """Возвращает все задачи, статистику и дату."""
    return JSONResponse(build_state_payload())


async def post_prioritize(request: Request) -> JSONResponse:
    """ИИ-точка 1: разбирает список дел и расставляет приоритеты."""
    body = await request.json()
    raw_tasks = (body.get("raw_tasks") or "").strip()
    urgent_text = (body.get("urgent_text") or "").strip()
    important_text = (body.get("important_text") or "").strip()
    hard_text = (body.get("hard_text") or "").strip()

    if not raw_tasks:
        return JSONResponse({"error": "Напиши хотя бы одно дело в списке."}, status_code=400)

    db.save_form_draft(raw_tasks, urgent_text, important_text, hard_text)

    try:
        parsed_tasks = await run_in_threadpool(
            ai.prioritize_tasks, raw_tasks, urgent_text, important_text, hard_text
        )
    except Exception as err:
        logging.warning("Error in /api/prioritize: %s", err)
        return JSONResponse({"error": ai.format_error(err)}, status_code=400)

    if not parsed_tasks:
        return JSONResponse({"error": "Не удалось выделить задачи из текста."}, status_code=400)

    db.replace_prioritized_tasks(parsed_tasks)
    return JSONResponse(build_state_payload())


async def post_add_task(request: Request) -> JSONResponse:
    """ИИ-точка 4: добавляет одну задачу, извлекая срок и время из текста."""
    body = await request.json()
    raw_line = (body.get("text") or "").strip()
    if not raw_line:
        return JSONResponse({"error": "Пустая строка задачи."}, status_code=400)

    parsed = await run_in_threadpool(ai.parse_single_task, raw_line)
    db.add_single_task(
        title=parsed["title"],
        deadline_label=parsed["deadline_label"],
        estimated_minutes=parsed["estimated_minutes"],
        why_selected=parsed["why_selected"],
        steps=parsed["steps"],
    )
    return JSONResponse(build_state_payload())


async def post_toggle_task(request: Request) -> JSONResponse:
    """Переключает статус выполнения задачи."""
    task_id = int(request.path_params["task_id"])
    db.toggle_task_done(task_id)
    return JSONResponse(build_state_payload())


async def post_focus_task(request: Request) -> JSONResponse:
    """Ставит выбранную задачу в фокус."""
    task_id = int(request.path_params["task_id"])
    db.set_focus_task(task_id)
    return JSONResponse(build_state_payload())


async def post_cycle_focus(_request: Request) -> JSONResponse:
    """Переключает фокус на следующую активную задачу."""
    db.cycle_focus_task()
    return JSONResponse(build_state_payload())


async def post_pick_for_time(request: Request) -> JSONResponse:
    """Выбирает задачу, подходящую под доступное время."""
    body = await request.json()
    minutes = int(body.get("minutes", 30))
    db.pick_focus_for_budget(minutes)
    return JSONResponse(build_state_payload())


async def post_delete_task(request: Request) -> JSONResponse:
    """Удаляет задачу из базы."""
    task_id = int(request.path_params["task_id"])
    db.delete_task(task_id)
    return JSONResponse(build_state_payload())


async def post_toggle_step(request: Request) -> JSONResponse:
    """Отмечает или снимает шаг на экране фокус-сессии."""
    task_id = int(request.path_params["task_id"])
    step_idx = int(request.path_params["step_idx"])
    db.toggle_step_done(task_id, step_idx)
    return JSONResponse(build_state_payload())


async def post_shrink_step(request: Request) -> JSONResponse:
    """ИИ-точка 3: уменьшает первый шаг, если начать всё равно тяжело."""
    task_id = int(request.path_params["task_id"])
    task = db.get_task(task_id)
    if not task:
        return JSONResponse({"error": "Задача не найдена."}, status_code=404)

    current_step = task["steps"][0]["title"] if task["steps"] else task["title"]
    try:
        shrunk = await run_in_threadpool(ai.shrink_first_step, task["title"], current_step)
    except Exception as err:
        logging.warning("Error in /api/tasks/%s/shrink-step: %s", task_id, err)
        return JSONResponse({"error": ai.format_error(err)}, status_code=400)

    db.replace_first_step(task_id, shrunk["title"], shrunk["minutes"])
    return JSONResponse(build_state_payload())


async def post_focus_complete(request: Request) -> JSONResponse:
    """Записывает отработанные минуты фокус-сессии в статистику дня."""
    body = await request.json()
    minutes = int(body.get("minutes", 0))
    db.add_focus_minutes(minutes)
    return JSONResponse(build_state_payload())


def create_app() -> Starlette:
    """Создаёт и настраивает приложение Starlette."""
    db.init_db()
    routes = [
        Route("/", homepage, methods=["GET"]),
        Route("/api/state", get_state, methods=["GET"]),
        Route("/api/prioritize", post_prioritize, methods=["POST"]),
        Route("/api/tasks", post_add_task, methods=["POST"]),
        Route("/api/tasks/{task_id:int}/toggle", post_toggle_task, methods=["POST"]),
        Route("/api/tasks/{task_id:int}/focus", post_focus_task, methods=["POST"]),
        Route("/api/tasks/{task_id:int}/delete", post_delete_task, methods=["POST"]),
        Route("/api/tasks/{task_id:int}/steps/{step_idx:int}/toggle", post_toggle_step, methods=["POST"]),
        Route("/api/tasks/{task_id:int}/shrink-step", post_shrink_step, methods=["POST"]),
        Route("/api/focus/next", post_cycle_focus, methods=["POST"]),
        Route("/api/focus/pick-time", post_pick_for_time, methods=["POST"]),
        Route("/api/focus/complete", post_focus_complete, methods=["POST"]),
    ]
    return Starlette(routes=routes)


def is_port_open(host: str, port: int) -> bool:
    """Проверяет, не запущен ли уже сервер на нужном порту."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


app = create_app()

if __name__ == "__main__":
    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        encoding="utf-8",
    )
    if not is_port_open("127.0.0.1", 8000):
        uvicorn.run(app, host="127.0.0.1", port=8000, log_config=None)
