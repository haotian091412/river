from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from river import linear_model, metrics, naive_bayes, neighbors, preprocessing
from river.datasets import synth

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

                if hasattr(self.model, "predict_proba_one"):
                    proba = self.model.predict_proba_one(features)
                    prob_pos = proba.get(True, 0.5) if isinstance(proba, dict) else 0.5
                else:
                    pred = self.model.predict_one(features)
                    prob_pos = 1.0 if pred else 0.0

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

    def process_next_sample(self) -> dict[str, Any]:
        if self.model is None or self.dataset_iter is None:
            return None

        try:
            x, y_true = next(self.dataset_iter)
        except StopIteration:
            return None

        y_pred = self.model.predict_one(x)
        proba = None
        if hasattr(self.model, "predict_proba_one"):
            proba = self.model.predict_proba_one(x)

        self.model.learn_one(x, y_true)

        if y_pred is not None:
            for metric in self.metrics.values():
                metric.update(y_true, y_pred)

        self.sample_count += 1

        is_correct = y_pred == y_true if y_pred is not None else False

        return {
            "x": x[0],
            "y": x[1],
            "z": proba.get(True, 0.5) if proba else (1.0 if y_pred else 0.0),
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
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_text(json.dumps(message))
            except Exception:
                pass


manager = ConnectionManager()
streaming_task = None


async def stream_samples():
    while True:
        if demo.is_running and demo.model is not None:
            sample = demo.process_next_sample()
            if sample:
                await manager.broadcast({"type": "sample", "sample": sample})

                if demo.sample_count % 10 == 0:
                    surface = demo.get_decision_surface()
                    await manager.broadcast({"type": "decision_surface", "surface": surface})

        await asyncio.sleep(demo.speed)


@app.on_event("startup")
async def startup_event():
    global streaming_task
    streaming_task = asyncio.create_task(stream_samples())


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

            if message["type"] == "start":
                demo.is_running = True
                demo.speed = message.get("speed", 0.1)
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
    return FileResponse("3d_decision_boundary_demo/static/index.html")


app.mount("/static", StaticFiles(directory="3d_decision_boundary_demo/static"), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
