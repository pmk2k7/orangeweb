import os
import sys
import socket
import webbrowser
import uvicorn

def find_available_port(start_port=8050, max_attempts=20):
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 8050

if __name__ == "__main__":
    # Check if 8000 is available first, else pick 8050
    port = 8000
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", 8000))
        except OSError:
            port = find_available_port(8050)

    url = f"http://localhost:{port}"
    print("=" * 65)
    print(" [TNSPARK DataFlow] Visual Data Mining & Machine Learning")
    print(f" Web Server live at: {url}")
    print("=" * 65)

    if "--open" in sys.argv or "-o" in sys.argv:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    uvicorn.run("backend.main:app", host="127.0.0.1", port=port, log_level="info")
