"""Serve the monitor layout and the latest reading on the same computer."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
import time

import cv2

from collect_manual_batch import preview


class ReadingWebDisplay:
    def __init__(self, prediction_enabled):
        interface = Path(__file__).with_name('Interface.html').read_bytes()
        self.reading = (None, '', None, '読み取り画像を待っています。')
        self.next_preview = 0.0
        display = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/':
                    body = interface
                    content_type = 'text/html; charset=utf-8'
                elif self.path == '/reading':
                    image, text, words, status = display.reading
                    body = json.dumps({
                        'image': image,
                        'text': text,
                        'suggestions': None if words is None else [word._asdict() for word in words],
                        'status': status,
                        'predictionEnabled': prediction_enabled,
                    }, ensure_ascii=False).encode('utf-8')
                    content_type = 'application/json; charset=utf-8'
                else:
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                # Polling the reading should not fill the terminal with access logs.
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 8765), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/'

    def update(self, frame, text, words, status):
        image = self.reading[0]
        now = time.monotonic()
        if now >= self.next_preview:
            self.next_preview = now + 0.25
            ok, jpeg = cv2.imencode('.jpg', preview(frame)[0], [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                image = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode('ascii')
        self.reading = (image, text, words, status)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
