import threading
import uuid

from flask import Flask, render_template, jsonify, request
from services.research_service import research_task


app = Flask(
    __name__,
    template_folder="frontend/templates",
    static_folder="frontend/static"
)


# --------------------------------------------------
# BACKGROUND TASK STORAGE
# --------------------------------------------------

TASKS = {}
TASKS_LOCK = threading.Lock()


# --------------------------------------------------
# RESEARCH EXECUTION PLAN
# --------------------------------------------------

PLAN = [
    "Understand the user's goal and requirements.",
    "Search the web using Tavily.",
    "Collect and check source links.",
    "Analyse retrieved evidence using the available AI provider.",
    "Prepare the final research report."
]


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/api/health")
def health():
    return jsonify({
        "status": "success",
        "message": "TaskPilot AI is running!",
        "project": "TaskPilot AI"
    })


# --------------------------------------------------
# BACKGROUND RESEARCH WORKER
# --------------------------------------------------

def run_background_task(task_id, task):

    def progress_callback(update):

        with TASKS_LOCK:

            if task_id in TASKS:

                TASKS[task_id].update({
                    "stage": update.get("stage", "working"),
                    "progress": update.get("progress", 0),
                    "message": update.get("message", "Working...")
                })

    try:

        result = research_task(
            task,
            progress_callback=progress_callback
        )

        with TASKS_LOCK:

            TASKS[task_id].update({
                "status": "completed",
                "stage": "completed",
                "progress": 100,
                "message": "Research report is ready.",
                "analysis": result["analysis"],
                "sources": result["sources"],
                "claim_evidence": result.get("claim_evidence", []),
                "self_check": result.get("self_check", {})
            })

    except Exception as error:

        print(
            "TaskPilot background research error:",
            str(error)
        )

        with TASKS_LOCK:

            TASKS[task_id].update({
                "status": "failed",
                "stage": "failed",
                "message": "Research could not be completed.",
                "error": (
                    "Please check your API configuration "
                    "and try again."
                )
            })


# --------------------------------------------------
# START BACKGROUND RESEARCH
# --------------------------------------------------

@app.route("/api/agent/start", methods=["POST"])
def start_agent():

    data = request.get_json(silent=True) or {}

    task = data.get("task", "")

    if not isinstance(task, str) or not task.strip():

        return jsonify({
            "status": "error",
            "error": "Please enter a valid task."
        }), 400

    task = task.strip()

    if len(task) > 5000:

        return jsonify({
            "status": "error",
            "error": "Please keep your task under 5000 characters."
        }), 400

    task_id = uuid.uuid4().hex

    with TASKS_LOCK:

        TASKS[task_id] = {
            "status": "running",
            "task": task,
            "plan": PLAN,
            "stage": "starting",
            "progress": 0,
            "message": "TaskPilot is preparing your task."
        }

    worker = threading.Thread(
        target=run_background_task,
        args=(task_id, task),
        daemon=True
    )

    worker.start()

    return jsonify({
        "status": "success",
        "task_id": task_id,
        "message": "Your research task has started."
    })


# --------------------------------------------------
# CHECK BACKGROUND RESEARCH PROGRESS
# --------------------------------------------------

@app.route("/api/agent/status/<task_id>", methods=["GET"])
def agent_status(task_id):

    with TASKS_LOCK:

        task_data = TASKS.get(task_id)

        if task_data is None:

            return jsonify({
                "status": "error",
                "error": "Research task not found."
            }), 404

        return jsonify(task_data)


# --------------------------------------------------
# ORIGINAL SYNCHRONOUS ENDPOINT
# --------------------------------------------------

@app.route("/api/agent", methods=["POST"])
def run_agent():

    data = request.get_json(silent=True) or {}

    task = data.get("task", "")

    if not isinstance(task, str) or not task.strip():

        return jsonify({
            "error": "Please enter a valid task."
        }), 400

    task = task.strip()

    if len(task) > 5000:

        return jsonify({
            "error": "Research task is too long."
        }), 400

    try:

        result = research_task(task)

        return jsonify({
            "status": "success",
            "task": task,
            "plan": PLAN,
            "message": "Research completed successfully!",
            "analysis": result["analysis"],
            "sources": result["sources"],
            "claim_evidence": result.get("claim_evidence", []),
            "self_check": result.get("self_check", {})
        })

    except Exception as error:

        print(
            "TaskPilot research error:",
            str(error)
        )

        return jsonify({
            "status": "error",
            "error": (
                "Research could not be completed. "
                "Please check your API configuration "
                "and try again."
            )
        }), 500


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
