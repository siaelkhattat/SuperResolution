"""Lance SuperRes Studio :  python -m app   (depuis le dossier SuperResolution)

Ouvre http://localhost:8000 dans le navigateur. Arrêt : Ctrl + C dans le terminal.
Options : --port 8001  --no-browser
"""
import argparse, socket, threading, webbrowser

import uvicorn


def free_port(start):
    for port in range(start, start + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("aucun port libre")


def main():
    ap = argparse.ArgumentParser(description="SuperRes Studio")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    port = free_port(a.port)
    url = f"http://localhost:{port}"
    print(f"SuperRes Studio : {url}   (API : {url}/docs)   Ctrl + C pour arrêter", flush=True)
    if not a.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run("app.backend.server:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
