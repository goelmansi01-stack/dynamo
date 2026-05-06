import asyncio
import json
import os
import re
import uuid
from typing import Optional

from anthropic import Anthropic
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI()
client = Anthropic()

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
#  Session store  (in-memory)
# ─────────────────────────────────────────────

sessions: dict[str, dict] = {}
# sessions[session_id] = {
#   "task_list": SharedTaskList,
#   "results":   list,
#   "status":    "running" | "done",
#   "events":    list,          # full event log for late-joiners
#   "clients":   set[WebSocket] # all connected WS clients
# }


# ─────────────────────────────────────────────
#  Shared Task List
# ─────────────────────────────────────────────

class SharedTaskList:
    def __init__(self):
        self.tasks: list[dict] = []
        self._lock = asyncio.Lock()

    def snapshot(self) -> list[dict]:
        return [t.copy() for t in self.tasks]

    async def add_task(self, description: str, task_type: str) -> dict:
        async with self._lock:
            task = {
                "id": str(uuid.uuid4())[:6],
                "description": description,
                "type": task_type,
                "status": "pending",
                "claimed_by": None,
                "result": None,
                "human_note": None,
            }
            self.tasks.append(task)
            return task.copy()

    async def claim_next(self, teammate_id: str) -> Optional[dict]:
        async with self._lock:
            for task in self.tasks:
                if task["status"] == "pending":
                    task["status"] = "in_progress"
                    task["claimed_by"] = teammate_id
                    return task.copy()
        return None

    async def complete(self, task_id: str, result: str) -> dict:
        async with self._lock:
            for task in self.tasks:
                if task["id"] == task_id:
                    task["status"] = "done"
                    task["result"] = result
                    return task.copy()
        return {}

    async def add_human_note(self, task_id: str, note: str) -> dict:
        async with self._lock:
            for task in self.tasks:
                if task["id"] == task_id:
                    task["human_note"] = note
                    return task.copy()
        return {}

    async def apply_human_edit(self, task_id: str, edited_result: str, edited_by: str) -> dict:
        async with self._lock:
            for task in self.tasks:
                if task["id"] == task_id:
                    task["result"] = edited_result
                    task["last_edited_by"] = edited_by
                    return task.copy()
        return {}


# ─────────────────────────────────────────────
#  Broadcast helpers
# ─────────────────────────────────────────────

async def broadcast(session_id: str, message: dict):
    """Send a message to all clients in a session and store in event log."""
    session = sessions.get(session_id)
    if not session:
        return
    session["events"].append(message)
    dead = set()
    for ws in session["clients"]:
        try:
            await ws.send_json(message)
        except Exception:
            dead.add(ws)
    session["clients"] -= dead


# ─────────────────────────────────────────────
#  Agents
# ─────────────────────────────────────────────

async def team_lead(goal: str, session_id: str):
    session = sessions[session_id]
    task_list: SharedTaskList = session["task_list"]

    await broadcast(session_id, {
        "type": "agent_update",
        "agent": "team_lead",
        "status": "active",
        "message": f'Analyzing goal: "{goal}"',
    })

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=800,
        messages=[{
            "role": "user",
            "content": (
                f"You are a Team Lead agent. Break this goal into exactly 3 focused tasks for your teammates.\n\n"
                f"Goal: {goal}\n\n"
                f"Reply with ONLY a valid JSON array, no extra text:\n"
                f'[{{"description": "...", "type": "research|write|analyze"}}, ...]'
            ),
        }],
    )

    raw = response.content[0].text.strip()
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        await broadcast(session_id, {"type": "error", "message": "Team Lead failed to produce tasks."})
        return []

    tasks_data = json.loads(match.group())
    created = []
    for t in tasks_data[:3]:
        task = await task_list.add_task(t["description"], t.get("type", "general"))
        created.append(task)
        await broadcast(session_id, {
            "type": "task_created",
            "task": task,
            "tasks_snapshot": task_list.snapshot(),
        })
        await asyncio.sleep(0.3)

    await broadcast(session_id, {
        "type": "agent_update",
        "agent": "team_lead",
        "status": "done",
        "message": f"Created {len(created)} tasks. Teammates, go!",
    })
    return created


async def teammate(teammate_id: str, session_id: str):
    session = sessions[session_id]
    task_list: SharedTaskList = session["task_list"]
    results: list = session["results"]

    await asyncio.sleep(0.2 * int(teammate_id[-1]))

    await broadcast(session_id, {
        "type": "agent_update",
        "agent": teammate_id,
        "status": "idle",
        "message": "Ready. Looking for a task...",
    })

    task = await task_list.claim_next(teammate_id)
    if not task:
        await broadcast(session_id, {
            "type": "agent_update",
            "agent": teammate_id,
            "status": "idle",
            "message": "No task available for me.",
        })
        return

    await broadcast(session_id, {
        "type": "agent_update",
        "agent": teammate_id,
        "status": "active",
        "message": f'Claimed: "{task["description"]}"',
    })
    await broadcast(session_id, {
        "type": "task_update",
        "task_id": task["id"],
        "status": "in_progress",
        "claimed_by": teammate_id,
        "tasks_snapshot": task_list.snapshot(),
    })

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        messages=[{
            "role": "user",
            "content": (
                f"You are a specialist agent. Complete this task with a clear, concise response.\n\n"
                f"Task: {task['description']}\n\n"
                f"Keep your response focused and under 250 words."
            ),
        }],
    )

    result_text = response.content[0].text.strip()
    completed_task = await task_list.complete(task["id"], result_text)

    results.append({
        "task": task["description"],
        "type": task["type"],
        "task_id": task["id"],
        "completed_by": teammate_id,
        "result": result_text,
    })

    await broadcast(session_id, {
        "type": "task_update",
        "task_id": task["id"],
        "status": "done",
        "result": result_text,
        "tasks_snapshot": task_list.snapshot(),
    })
    await broadcast(session_id, {
        "type": "agent_update",
        "agent": teammate_id,
        "status": "done",
        "message": f'Done: "{task["description"][:50]}..."',
    })


async def run_session(session_id: str, goal: str):
    """Full agent team run for a session."""
    await team_lead(goal, session_id)
    await asyncio.gather(
        teammate("teammate_1", session_id),
        teammate("teammate_2", session_id),
        teammate("teammate_3", session_id),
    )

    session = sessions[session_id]
    results = session["results"]

    await broadcast(session_id, {
        "type": "agent_update",
        "agent": "team_lead",
        "status": "summarizing",
        "message": "All tasks done. Compiling final summary...",
    })

    summary_response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{
            "role": "user",
            "content": (
                f"You are the Team Lead. Your team completed these tasks for: '{goal}'\n\n"
                + "\n".join([f"- {r['task']}: {r['result']}" for r in results])
                + "\n\nWrite a short summary of what was accomplished."
            ),
        }],
    )

    await broadcast(session_id, {
        "type": "complete",
        "results": results,
        "summary": summary_response.content[0].text.strip(),
    })

    session["status"] = "done"


# ─────────────────────────────────────────────
#  WebSocket: Team Lead (creates session)
# ─────────────────────────────────────────────

@app.websocket("/ws/lead")
async def ws_lead(ws: WebSocket):
    await ws.accept()
    try:
        data = await ws.receive_json()
        goal = data.get("goal", "").strip()
        if not goal:
            await ws.send_json({"type": "error", "message": "No goal provided."})
            return

        session_id = str(uuid.uuid4())[:8]
        sessions[session_id] = {
            "task_list": SharedTaskList(),
            "results": [],
            "status": "running",
            "events": [],
            "clients": {ws},
        }

        # Tell the lead page its session ID so it can share links
        await ws.send_json({"type": "session_created", "session_id": session_id})

        # Run the team in the background so new WS clients can join mid-run
        asyncio.create_task(run_session(session_id, goal))

        # Keep connection alive and handle human notes
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "human_note":
                task_list: SharedTaskList = sessions[session_id]["task_list"]
                await task_list.add_human_note(msg["task_id"], msg["note"])
                await broadcast(session_id, {
                    "type": "human_note_added",
                    "task_id": msg["task_id"],
                    "note": msg["note"],
                    "tasks_snapshot": task_list.snapshot(),
                })
            elif msg.get("type") == "human_edit":
                task_list: SharedTaskList = sessions[session_id]["task_list"]
                await task_list.apply_human_edit(msg["task_id"], msg["edited_result"], msg.get("edited_by", "lead"))
                await broadcast(session_id, {
                    "type": "human_edit_applied",
                    "task_id": msg["task_id"],
                    "edited_result": msg["edited_result"],
                    "edited_by": msg.get("edited_by", "lead"),
                    "tasks_snapshot": task_list.snapshot(),
                })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


# ─────────────────────────────────────────────
#  WebSocket: Teammate observer (joins session)
# ─────────────────────────────────────────────

@app.websocket("/ws/teammate/{session_id}/{teammate_id}")
async def ws_teammate(ws: WebSocket, session_id: str, teammate_id: str):
    await ws.accept()

    session = sessions.get(session_id)
    if not session:
        await ws.send_json({"type": "error", "message": f"Session '{session_id}' not found."})
        await ws.close()
        return

    # Send all past events so late-joiners catch up
    for event in session["events"]:
        await ws.send_json(event)

    session["clients"].add(ws)

    try:
        # Keep alive + accept human notes from this teammate's page
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "human_note":
                task_list: SharedTaskList = session["task_list"]
                await task_list.add_human_note(msg["task_id"], msg["note"])
                await broadcast(session_id, {
                    "type": "human_note_added",
                    "task_id": msg["task_id"],
                    "note": msg["note"],
                    "tasks_snapshot": task_list.snapshot(),
                })
            elif msg.get("type") == "human_edit":
                task_list: SharedTaskList = session["task_list"]
                await task_list.apply_human_edit(msg["task_id"], msg["edited_result"], teammate_id)
                await broadcast(session_id, {
                    "type": "human_edit_applied",
                    "task_id": msg["task_id"],
                    "edited_result": msg["edited_result"],
                    "edited_by": teammate_id,
                    "tasks_snapshot": task_list.snapshot(),
                })
    except WebSocketDisconnect:
        session["clients"].discard(ws)
    except Exception:
        session["clients"].discard(ws)


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "lead.html"))

@app.get("/lead")
def serve_lead():
    return FileResponse(os.path.join(FRONTEND_DIR, "lead.html"))

@app.get("/teammate")
def serve_teammate():
    return FileResponse(os.path.join(FRONTEND_DIR, "teammate.html"))

@app.get("/health")
def health():
    return {"status": "ok"}
