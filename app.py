import os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, jsonify, request

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def get_assets():
    """Muat model, scaler, meta, dan data sekali saja (lazy)."""
    if not _cache:
        from tensorflow.keras.models import load_model
        _cache["model"] = load_model(os.path.join(BASE, "model_lstm.keras"))
        _cache["scaler"] = joblib.load(os.path.join(BASE, "scaler.joblib"))
        _cache["meta"] = joblib.load(os.path.join(BASE, "meta.joblib"))
        _cache["daily"] = pd.read_csv(os.path.join(BASE, "daily_revenue.csv"),
                                      index_col="Date", parse_dates=True)
        tp = os.path.join(BASE, "test_predictions.csv")
        _cache["test"] = pd.read_csv(tp, parse_dates=["Date"]) if os.path.exists(tp) else None
    return _cache


def forecast(n):
    a = get_assets()
    model, scaler, daily, T = a["model"], a["scaler"], a["daily"], a["meta"]["timesteps"]
    window = scaler.transform(daily.values)[-T:].reshape(1, T, 1)
    out = []
    for _ in range(n):
        p = model.predict(window, verbose=0)[0, 0]
        out.append(p)
        window = np.concatenate([window[:, 1:, :], [[[p]]]], axis=1)
    values = scaler.inverse_transform(np.array(out).reshape(-1, 1)).ravel()
    # data tidak memiliki transaksi hari Sabtu -> lewati
    dates, d = [], daily.index[-1]
    while len(dates) < n:
        d += pd.Timedelta(days=1)
        if d.dayofweek != 5:
            dates.append(d)
    return [{"date": x.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
            for x, v in zip(dates, values)]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/history")
def api_history():
    a = get_assets()
    daily = a["daily"]
    payload = {
        "dates": daily.index.strftime("%Y-%m-%d").tolist(),
        "values": daily["Revenue"].round(2).tolist(),
        "rmse": round(a["meta"]["rmse"], 2),
        "mae": round(a["meta"]["mae"], 2),
        "test": None,
    }
    if a["test"] is not None:
        t = a["test"]
        payload["test"] = {
            "dates": t["Date"].dt.strftime("%Y-%m-%d").tolist(),
            "actual": t["Actual"].round(2).tolist(),
            "pred": t["Predicted"].round(2).tolist(),
        }
    return jsonify(payload)


@app.route("/api/forecast")
def api_forecast():
    try:
        n = max(1, min(30, int(request.args.get("n", 7))))
    except ValueError:
        n = 7
    return jsonify({"n": n, "forecast": forecast(n)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
