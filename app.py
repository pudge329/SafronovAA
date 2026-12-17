import pickle
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template
from sklearn.metrics import silhouette_score

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    """Генерация и запись в таблицу history новых показаний метеостанции.
    Студент может вызвать её из /api/train, чтобы сымитировать работу станции.
    Возвращает список добавленных строк (Temperature, Humidity).
    """
    if n is None:
        n = random_batch_size()
    rows = generate_batch(n)
    conn = get_db()
    cur = conn.cursor()
    cur.executemany(
        "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)", rows
    )
    conn.commit()
    conn.close()
    return rows


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/train", methods=["POST"])
def train_model():
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    current_version = 1

    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Файл модели model.pkl не найден.")

        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)

        model = payload["model"]
        current_version = int(payload.get("version", 1))
        new_version = current_version + 1

        new_rows = add_new_batch()

        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT Temperature, Humidity FROM history")
        all_rows = cur.fetchall()
        conn.close()

        if len(all_rows) < model.n_clusters:
            raise ValueError("Недостаточно данных в таблице history для дообучения.")

        X_new = np.array(new_rows, dtype=float)
        X_all = np.array(
            [(r["Temperature"], r["Humidity"]) for r in all_rows], dtype=float
        )

        model.partial_fit(X_new)

        labels = model.predict(X_all)
        inertia = round(float(-model.score(X_all)), 4)

        if len(set(labels)) > 1:
            silhouette = round(float(silhouette_score(X_all, labels)), 4)
        else:
            silhouette = None

        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "version": new_version}, f)

        conn = get_db()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette)
            VALUES (?, ?, ?, ?, ?)
            """,
            (timestamp, f"v{new_version}", "success", inertia, silhouette),
        )
        conn.commit()
        conn.close()

        return jsonify({
            "status": "success",
            "message": f"Модель дообучена до v{new_version} (+{len(new_rows)} записей)",
            "version": f"v{new_version}",
            "inertia": inertia,
            "silhouette": silhouette,
        })

    except Exception as e:
        try:
            conn = get_db()
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette)
                VALUES (?, ?, ?, ?, ?)
                """,
                (timestamp, f"v{current_version}", f"error: {e}", None, None),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

        return jsonify({"error": f"Ошибка дообучения: {e}"}), 500


@app.route("/api/training_logs", methods=["GET"])
def get_training_logs():
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, timestamp, model_version, status, inertia, silhouette
            FROM training_logs
            ORDER BY id DESC
            """
        )
        rows = [dict(row) for row in cur.fetchall()]
        conn.close()
        return jsonify({"logs": rows})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
