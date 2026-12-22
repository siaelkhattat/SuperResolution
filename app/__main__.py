"""Lance SuperRes Studio :  python -m app   (depuis le dossier SuperResolution)

L'application s'ouvre dans sa propre fenêtre (Edge ou Chrome en mode application) ;
la fermer arrête le serveur. Sans Edge ni Chrome, elle s'ouvre dans le navigateur habituel.

Options :
  --raccourci    crée l'icône « SuperRes Studio » sur le bureau (Windows), puis quitte
  --navigateur   ouvre dans un onglet du navigateur au lieu d'une fenêtre
  --serveur      lance seulement le serveur (rien ne s'ouvre)  ·  --port 8001
"""
import argparse, json, os, shutil, socket, subprocess, sys, threading, time, urllib.request, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ICON = HERE / "frontend" / "img" / "icon.ico"
HOME = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "SuperResStudio"


def free_port(start):
    for port in range(start, start + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("aucun port libre")


def running_instance(start):
    """Port d'un SuperRes Studio déjà lancé (pour ne pas charger les modèles deux fois), sinon None."""
    for port in range(start, start + 20):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.3) as r:
                if json.load(r).get("app") == "SuperRes Studio":
                    return port
        except Exception:
            pass
    return None


def find_browser():
    """Edge ou Chrome/Chromium : ils savent ouvrir une page dans une fenêtre d'application."""
    cands = []
    for base in (os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES"), os.environ.get("LOCALAPPDATA")):
        if base:
            cands += [Path(base) / "Microsoft/Edge/Application/msedge.exe", Path(base) / "Google/Chrome/Application/chrome.exe"]
    cands += [Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
              Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
    for c in cands:
        if c.exists():
            return str(c)
    for name in ("microsoft-edge", "google-chrome", "chromium", "chromium-browser"):
        if shutil.which(name):
            return shutil.which(name)
    return None


def open_window(url):
    """Ouvre la fenêtre ; renvoie le processus (attendre sa fin = fenêtre fermée) ou None."""
    exe = find_browser()
    if not exe:
        webbrowser.open(url)
        return None
    HOME.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={HOME / 'fenetre'}", "--window-size=1440,920",
                             "--no-first-run", "--no-default-browser-check", "--disable-features=Translate"])


def make_shortcut():
    if os.name != "nt":
        sys.exit("Le raccourci sur le bureau n'existe que sous Windows. Lancer : python -m app")
    pyw = Path(sys.executable).with_name("pythonw.exe")
    exe = pyw if pyw.exists() else Path(sys.executable)
    ps = f"""
$d = [Environment]::GetFolderPath('Desktop')
$s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'SuperRes Studio.lnk'))
$s.TargetPath = '{exe}'
$s.Arguments = '-m app'
$s.WorkingDirectory = '{REPO}'
$s.IconLocation = '{ICON}'
$s.Description = 'SuperRes Studio : super-resolution x4'
$s.Save()
Write-Output (Join-Path $d 'SuperRes Studio.lnk')"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if r.returncode:
        sys.exit("Raccourci non créé : " + r.stderr.strip())
    print("Raccourci créé :", r.stdout.strip(), "\nDouble-cliquez dessus pour ouvrir SuperRes Studio.")


def main():
    ap = argparse.ArgumentParser(description="SuperRes Studio")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--raccourci", action="store_true")
    ap.add_argument("--navigateur", action="store_true")
    ap.add_argument("--serveur", action="store_true")
    a = ap.parse_args()
    os.chdir(REPO); sys.path.insert(0, str(REPO))
    if sys.stdout is None:                           # lancé par le raccourci (pythonw) : pas de console
        HOME.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(HOME / "journal.txt", "a", encoding="utf-8", buffering=1)
    if a.raccourci:
        return make_shortcut()

    port = running_instance(a.port)
    if port and not a.serveur:                       # déjà ouvert : nouvelle fenêtre sur le même serveur
        url = f"http://localhost:{port}"
        webbrowser.open(url) if a.navigateur else open_window(url)
        return
    import uvicorn
    port = free_port(a.port)
    url = f"http://localhost:{port}"
    print(f"SuperRes Studio : {url}   (API : {url}/docs)   Ctrl + C pour arrêter", flush=True)
    server = uvicorn.Server(uvicorn.Config("app.backend.server:app", host="127.0.0.1", port=port, log_level="warning"))

    def opener():
        while not server.started:
            time.sleep(0.1)
        if a.navigateur:
            webbrowser.open(url)
            return
        proc = open_window(url)
        if proc is not None:
            proc.wait()                              # la fenêtre est fermée : on arrête le serveur
            print("Fenêtre fermée : arrêt du serveur.", flush=True)
            server.should_exit = True

    if not a.serveur:
        threading.Thread(target=opener, daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
