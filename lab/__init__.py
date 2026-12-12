"""Application factory and API endpoints."""
from pathlib import Path

from .algorithms.gradient_descent import gradient_descent
from .algorithms.kmeans import kmeans
from .datasets import generate


def create_app():
    from flask import Flask, jsonify, render_template, request
    from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024

    @app.get("/")
    def index():
        photo_dir = Path(app.static_folder) / "evolution" / "photos"
        photos = sorted(
            (path for path in photo_dir.glob("*") if path.is_file()
             and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}),
            key=lambda path: path.name.casefold(),
        )
        return render_template("index.html", evolution_photos=photos)

    def payload():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValueError("Oczekiwano obiektu JSON.")
        return body

    @app.post("/api/datasets/generate")
    def dataset():
        body = payload()
        return jsonify(generate(**{key: body[key] for key in ("n", "clusters", "noise", "seed") if key in body}))

    @app.post("/api/kmeans")
    def run_kmeans():
        body = payload()
        return jsonify(kmeans(body.get("points"), body.get("k", 3),
                              body.get("seed", 42), body.get("max_iterations", 100)))

    @app.post("/api/knn/generate")
    def knn_dataset():
        from .algorithms.knn_web import dataset
        return jsonify(dataset(payload()))

    @app.post("/api/knn")
    def run_knn():
        from .algorithms.knn_web import classify
        return jsonify(classify(payload()))

    @app.post("/api/gradient")
    def run_gradient():
        body = payload()
        keys = ("n", "noise", "seed", "mode", "learning_rate", "max_iterations", "beta", "compare")
        return jsonify(gradient_descent(**{key: body[key] for key in keys if key in body}))

    @app.post("/api/nn/generate")
    def nn_dataset():
        from .algorithms.neural_network import generate_nn_dataset
        body = payload()
        keys = ("dataset", "n_samples", "noise", "seed")
        return jsonify(generate_nn_dataset(**{key: body[key] for key in keys if key in body}))

    @app.post("/api/nn/train")
    def run_nn():
        from .algorithms.neural_network import train_network
        return jsonify(train_network(payload()))

    @app.errorhandler(ValueError)
    @app.errorhandler(BadRequest)
    def invalid_input(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(error):
        return jsonify(error="Zbyt duży zbiór danych (limit 512 KB)."), 413

    return app
