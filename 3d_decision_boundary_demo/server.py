from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from river import linear_model, metrics, naive_bayes, neighbors, preprocessing
from river.datasets import synth

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

MODELS = {
    "logistic_regression": {
        "name": "Logistic Regression",
        "factory": lambda: preprocessing.StandardScaler() | linear_model.LogisticRegression(),
    },
    "perceptron": {
        "name": "Perceptron",
        "factory": lambda: preprocessing.StandardScaler() | linear_model.Perceptron(),
    },
    "naive_bayes": {
        "name": "Gaussian Naive Bayes",
        "factory": lambda: naive_bayes.GaussianNB(),
    },
    "knn": {
        "name": "K-Nearest Neighbors",
        "factory": lambda: neighbors.KNNClassifier(),
    },
}


class DecisionBoundaryDemo:
    def __init__(self):
        self.model = None
        self.current_model_name = "logistic_regression"
        self.metrics = {
            "accuracy": metrics.Accuracy(),
            "precision": metrics.Precision(),
            "recall": metrics.Recall(),
        }
        self.sample_count = 0
        self.dataset = None
        self.dataset_iter = None
        self.is_running = False
        self.speed = 0.1
        self.grid_resolution = 30

    def reset(self, model_name: str | None = None):
        if model_name:
            self.current_model_name = model_name
        self.model = MODELS[self.current_model_name]["factory"]()
        self.metrics = {
            "accuracy": metrics.Accuracy(),
            "precision": metrics.Precision(),
            "recall": metrics.Recall(),
        }
        self.sample_count = 0
        self.dataset = synth.RandomRBF(
            seed_model=42, seed_sample=42, n_classes=2, n_features=2, n_centroids=10
        )
        self.dataset_iter = iter(self.dataset)

        for _ in range(50):
            try:
                x, y = next(self.dataset_iter)
                self.model.learn_one(x, y)
            except StopIteration:
                break

        self.dataset = synth.RandomRBF(
            seed_model=42, seed_sample=42, n_classes=2, n_features=2, n_centroids=10
        )
        self.dataset_iter = iter(self.dataset)

    def get_decision_surface(self) -> dict[str, Any]:
        if self.model is None:
            return {"x": [], "y": [], "z": [], "colors": []}

        x_min, x_max = -0.5, 1.5
        y_min, y_max = -0.5, 1.5
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, self.grid_resolution),
            np.linspace(y_min, y_max, self.grid_resolution),
        )

        z = []
        colors = []
        for i in range(self.grid_resolution):
            for j in range(self.grid_resolution):
                x_val = xx[i, j]
                y_val = yy[i, j]
                features = {0: x_val, 1: y_val}

                try:
                    pred = self.model.predict_one(features)
                    prob_pos = 0.5

                    if hasattr(self.model, "predict_proba_one"):
                        proba = self.model.predict_proba_one(features)
                        if isinstance(proba, dict):
                            prob_pos = proba.get(True, 0.5)
                        elif hasattr(proba, '__getitem__'):
                            prob_pos = proba[True] if True in proba else 0.5
                    elif pred is not None:
                        prob_pos = 1.0 if pred else 0.0
                except Exception:
                    prob_pos = 0.5

                z.append(prob_pos)

                r = int(prob_pos * 255)
                b = int((1 - prob_pos) * 255)
                colors.append(f"rgb({r}, 100, {b})")

        return {
            "x": xx.flatten().tolist(),
            "y": yy.flatten().tolist(),
            "z": z,
            "colors": colors,
            "grid_size": self.grid_resolution,
        }

    def process_next_sample(self) -> dict[str, Any] | None:
        if self.model is None or self.dataset_iter is None:
            return None

        try:
            x, y_true = next(self.dataset_iter)
        except StopIteration:
            return None

        y_pred = self.model.predict_one(x)
        proba = None
        if hasattr(self.model, "predict_proba_one"):
            try:
                proba = self.model.predict_proba_one(x)
            except Exception:
                pass

        self.model.learn_one(x, y_true)

        if y_pred is not None:
            for metric in self.metrics.values():
                metric.update(y_true, y_pred)

        self.sample_count += 1

        is_correct = y_pred == y_true if y_pred is not None else False

        prob_z = 0.5
        if proba is not None:
            if isinstance(proba, dict):
                prob_z = proba.get(True, 0.5)
            elif hasattr(proba, '__getitem__'):
                prob_z = proba[True] if True in proba else 0.5
        elif y_pred is not None:
            prob_z = 1.0 if y_pred else 0.0

        return {
            "x": x[0],
            "y": x[1],
            "z": prob_z,
            "true_label": y_true,
            "predicted_label": y_pred,
            "is_correct": is_correct,
            "sample_count": self.sample_count,
            "metrics": {
                "accuracy": self.metrics["accuracy"].get(),
                "precision": self.metrics["precision"].get(),
                "recall": self.metrics["recall"].get(),
            },
        }


demo = DecisionBoundaryDemo()
demo.reset()


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections[:]:
            try:
                await connection.send_text(json.dumps(message))
            except Exception:
                self.disconnect(connection)


manager = ConnectionManager()
streaming_task: asyncio.Task | None = None


async def stream_samples():
    print("stream_samples task started")
    while True:
        try:
            if demo.is_running and demo.model is not None:
                print(f"Processing sample, is_running={demo.is_running}")
                sample = demo.process_next_sample()
                if sample:
                    print(f"Sample {sample['sample_count']} processed, is_correct={sample['is_correct']}")
                    await manager.broadcast({"type": "sample", "sample": sample})

                    if demo.sample_count % 10 == 0:
                        print(f"Generating decision surface at sample {demo.sample_count}")
                        surface = demo.get_decision_surface()
                        await manager.broadcast({"type": "decision_surface", "surface": surface})

            await asyncio.sleep(demo.speed)
        except Exception as e:
            print(f"Error in stream_samples: {e}")
            import traceback
            traceback.print_exc()
            await asyncio.sleep(0.1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global streaming_task
    streaming_task = asyncio.create_task(stream_samples())
    yield
    if streaming_task:
        streaming_task.cancel()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        surface = demo.get_decision_surface()
        await websocket.send_text(
            json.dumps(
                {
                    "type": "initial_state",
                    "surface": surface,
                    "model": demo.current_model_name,
                    "model_name": MODELS[demo.current_model_name]["name"],
                    "sample_count": demo.sample_count,
                    "metrics": {
                        "accuracy": demo.metrics["accuracy"].get(),
                        "precision": demo.metrics["precision"].get(),
                        "recall": demo.metrics["recall"].get(),
                    },
                    "is_running": demo.is_running,
                }
            )
        )

        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            print(f"Received message: {message['type']}")

            if message["type"] == "start":
                demo.is_running = True
                demo.speed = message.get("speed", 0.1)
                print(f"Starting stream, is_running={demo.is_running}, speed={demo.speed}")
                await manager.broadcast({"type": "status", "is_running": True})

            elif message["type"] == "stop":
                demo.is_running = False
                await manager.broadcast({"type": "status", "is_running": False})

            elif message["type"] == "reset":
                model_name = message.get("model", "logistic_regression")
                demo.is_running = False
                demo.reset(model_name)
                surface = demo.get_decision_surface()
                await manager.broadcast(
                    {
                        "type": "reset_complete",
                        "model": demo.current_model_name,
                        "model_name": MODELS[demo.current_model_name]["name"],
                        "surface": surface,
                        "sample_count": demo.sample_count,
                        "metrics": {
                            "accuracy": demo.metrics["accuracy"].get(),
                            "precision": demo.metrics["precision"].get(),
                            "recall": demo.metrics["recall"].get(),
                        },
                        "is_running": False,
                    }
                )

            elif message["type"] == "get_decision_surface":
                surface = demo.get_decision_surface()
                await websocket.send_text(json.dumps({"type": "decision_surface", "surface": surface}))

            elif message["type"] == "set_speed":
                demo.speed = message.get("speed", 0.1)
                await manager.broadcast({"type": "speed_updated", "speed": demo.speed})

    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.get("/")
async def root():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
