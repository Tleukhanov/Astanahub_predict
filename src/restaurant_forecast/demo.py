"""Local, single-user demonstration on published data only."""
import json
import sqlite3
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd

from . import cli, experiment
from .cli import OUT
from .purchasing import draft, RECIPES


def scenario(frame, changes, manual, *, policy="lost_sales"):
    base = frame[frame.h <= 3].pivot(index="date", columns="dish", values="forecast")
    original = {r["ingredient"]: r for r in draft(base, policy=policy)}
    adjusted = base.copy()
    for dish, qty in changes.items():
        if dish not in base.columns or type(qty) is not int or not 0 <= qty <= 10000:
            raise ValueError("Invalid portions")
        adjusted.loc[base.index[0], dish] = qty
    if manual.keys() - original.keys():
        raise ValueError("Unknown item")
    lines = []
    for line in draft(adjusted, policy=policy):
        item = line["ingredient"]
        packs = manual.get(item, line["packs"])
        if type(packs) is not int or not 0 <= packs <= 10000:
            raise ValueError("Invalid pack count")
        grams = packs*line["pack_g"]
        if 0 < grams < line["minimum_g"]:
            raise ValueError("Below minimum")
        lines.append(dict(**line, original_packs=original[item]["packs"],
                          final_packs=packs, final_g=grams,
                          short_g=max(0, line["deficit_g"]-grams),
                          final_surplus_g=line["surplus_g"]+grams-line["order_g"]))
    return dict(origin=frame.origin.iloc[0], dates=list(base.index),
                original=original, forecast=base.to_dict(), changes=changes,
                manual=manual, lines=lines, recipes=RECIPES,
                tomorrow=json.loads(frame[frame.h == 1].to_json(orient="records")))


def confirm(result, path):
    payload = json.dumps(result, sort_keys=True, allow_nan=False)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS confirmations "
                   "(id INTEGER PRIMARY KEY, payload TEXT UNIQUE, created TEXT)")
        db.execute("INSERT OR IGNORE INTO confirmations(payload, created) VALUES (?,?)",
                   (payload, datetime.now(timezone.utc).isoformat()))
        return db.execute("SELECT id FROM confirmations WHERE payload=?", (payload,)).fetchone()[0]


class Handler(BaseHTTPRequestHandler):
    def valid_host(self):
        hosts = self.headers.get_all("Host", [])
        port = self.server.server_port
        return len(hosts) == 1 and hosts[0].lower() in {
            f"127.0.0.1:{port}", f"localhost:{port}",
        }

    def reply(self, data, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data.encode())

    def do_GET(self):
        if not self.valid_host():
            return self.send_error(403)
        if self.path != "/":
            return self.send_error(404)
        page = Path(__file__).with_name("dashboard.html").read_text()
        self.reply(page.replace("__META__", json.dumps(self.server.meta)), "text/html")

    def do_POST(self):
        if (self.path not in ("/preview", "/confirm")
                or self.headers.get("Content-Type") != "application/json"
                or not self.valid_host()):
            return self.send_error(403)
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 8192:
                raise ValueError()
            body = json.loads(self.rfile.read(length))
            frame = self.server.frames[body["origin"]]
            result = scenario(frame, body["changes"], body["manual"],
                              policy=body.get("policy", "lost_sales"))
            result["model"] = self.server.meta["model"]
            if self.path == "/confirm":
                result["id"] = confirm(result, OUT / "orders.sqlite")
            self.reply(json.dumps(result, allow_nan=False))
        except (ValueError, KeyError, TypeError, AttributeError):
            self.reply('{"error":"invalid input"}', status=400)


def main():
    cli.main()
    experiment.main()
    rows = pd.read_csv(OUT / "intervals.csv", float_precision="round_trip")
    with HTTPServer(("127.0.0.1", 8765), Handler) as server:
        server.frames = dict(tuple(rows.groupby("origin")))
        selection = json.loads((OUT / "selection.json").read_text())
        server.meta = dict(origins=list(server.frames), model=selection,
                           quality=json.loads((OUT / "quality.json").read_text()))
        print("http://127.0.0.1:8765", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
