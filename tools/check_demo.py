"""Exercise the shipped Python engine through the live website in headless Chromium."""

import argparse
import json
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urljoin


class StaticFiles(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass


@contextmanager
def local_site():
    site = Path(__file__).resolve().parents[1] / "dist/site"
    if not (site / "index.html").is_file():
        raise SystemExit("Build the website first with python tools/build_demo.py")
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(StaticFiles, directory=str(site))) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join()


def check_flex_controls(page, url):
    """Test the online UI without a live inference host or any private artifacts."""
    from playwright.sync_api import expect

    requests = []
    player = {
        "board": ["." * 10] * 20,
        "active": [],
        "ghost": [],
        "next": list("JITOS"),
        "kind": "Z",
        "hold": None,
        "canHold": True,
        "pieces": 3,
        "lines": 0,
        "pending": 0,
        "attack": 0,
    }

    def route(ws):
        def receive(raw):
            command = json.loads(raw)
            requests.append(command)
            if command["type"] == "start":
                ws.send(
                    json.dumps(
                        {
                            "type": "state",
                            "tick": 30,
                            "players": [player, player],
                            "status": "playing",
                            "pps": command["pps"],
                            "paused": False,
                        }
                    )
                )
            elif command["type"] == "speed":
                ws.close()

        ws.on_message(receive)

    page.route_web_socket("ws://127.0.0.1:17832/duel", route)
    page.goto(url + "?mode=duel&level=flex&flexDev=1")
    expect(page.locator("#status")).to_have_text("Ready")
    expect(page.locator("#ppsValue")).to_have_text("3.0 PPS")
    assert not requests
    page.click("#action")
    expect(page.locator("#aiPps")).to_have_text("3.00")
    assert requests[0] == {"type": "start", "seed": 640016, "pps": 3}
    page.locator("#pps").fill("4.2")
    expect(page.locator("#status")).to_have_text("Disconnected")
    assert requests[-1] == {"type": "speed", "pps": 4.2}
    expect(page.locator("#duel")).to_be_enabled()
    print("Flex controls passed with a test socket.")


def exercise(url, channel):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as api:
        browser = api.chromium.launch(channel=channel, headless=True)
        page = browser.new_page(viewport={"width": 1320, "height": 860}, has_touch=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        research = page.get_by_role("link", name="Research", exact=True)
        expect(research).to_have_attribute("href", "paper.pdf")
        paper = page.request.get(urljoin(page.url, "paper.pdf"))
        if not paper.ok or not paper.body().startswith(b"%PDF-"):
            raise RuntimeError("The Research link must serve the paper as a PDF.")
        expect(page.locator("#status")).to_have_text("AI running", timeout=90000)
        expect(page.locator("#plot .comparison")).to_have_count(3)
        page.select_option("#speed", "2")
        expect(page.locator("#status")).to_have_text("40 lines cleared", timeout=90000)
        expect(page.locator("#clock")).to_have_text("00:18.267")
        pieces = page.locator("#stats b").nth(1)
        expect(pieces).to_have_text("107")
        print("Sprint: seed 620000, 40 lines in 548 ticks, 107 pieces.")
        page.click("#duel")
        page.select_option("#level", "easy")
        expect(page.locator("#status")).to_have_text("Ready")
        page.click("#action")
        expect(page.locator("#status")).to_have_text("In play")
        page.keyboard.press("Space")
        expect(pieces).to_have_text("1")
        page.keyboard.press("p")
        expect(page.locator("#status")).to_have_text("Paused")
        page.set_viewport_size({"width": 390, "height": 844})
        page.click("#action")
        page.locator('[data-key="32"]').tap()
        expect(pieces).to_have_text("2")
        page.click("#reset")
        expect(pieces).to_have_text("0")
        if url.startswith("http://127.0.0.1:"):
            check_flex_controls(page, url)
        if errors:
            raise RuntimeError(errors)
        print("Duel: keyboard, pause, touch and restart passed.")
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", help="Published site URL, including its trailing slash")
    parser.add_argument("--channel", help="Optional installed browser channel, e.g. chrome")
    args = parser.parse_args()
    if args.url:
        exercise(args.url, args.channel)
    else:
        with local_site() as url:
            exercise(url, args.channel)


if __name__ == "__main__":
    main()
