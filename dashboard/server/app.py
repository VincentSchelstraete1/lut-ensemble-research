"""Local read-only web server: a JSON API and the built pages. Standard library only."""
import argparse
import hashlib
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .index import REPO, Library

PAGES = REPO / 'dashboard/web/dist'
MAX_CURVES = 60


class Handler(BaseHTTPRequestHandler):
    library = None
    pages = PAGES
    protocol_version = 'HTTP/1.1'

    def do_GET(self):
        host = (self.headers.get('Host') or '').rsplit(':', 1)[0]
        if host not in ('localhost', '127.0.0.1'):   # other sites must not reach this server through the browser
            return self.reply(403, dict(error='Local access only'))
        url = urlparse(self.path)
        try:
            if url.path == '/api/index':
                return self.reply(200, self.library.index())
            if url.path == '/api/curves':
                ids = parse_qs(url.query).get('id', [])[:MAX_CURVES]
                return self.reply(200, self.library.curves(ids))
            if url.path.startswith('/api/'):
                return self.reply(404, dict(error='Unknown address'))
            return self.page(unquote(url.path))
        except BrokenPipeError:
            pass
        except Exception as e:
            self.log_error('%s', e)
            self.reply(500, dict(error=f'{type(e).__name__}: {e}'))

    def page(self, path):
        target = (self.pages / path.lstrip('/')).resolve()
        if not target.is_relative_to(self.pages.resolve()) or not target.is_file():
            target = self.pages / 'index.html'   # the browser handles page addresses
        if not target.is_file():
            return self.send(503, b'The pages are not built yet. See dashboard/README.md.', 'text/plain')
        kind = mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
        self.send(200, target.read_bytes(), kind)

    def reply(self, status, value):
        self.send(status, json.dumps(value, allow_nan=False).encode(), 'application/json')

    def send(self, status, body, kind):
        tag = f'"{hashlib.sha256(body).hexdigest()[:20]}"'
        if status == 200 and self.headers.get('If-None-Match') == tag:
            status, body = 304, b''
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('ETag', tag)
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def sources(paths):
    """Name each runs folder after the project that holds it."""
    out = {}
    for p in paths:
        p = Path(p).expanduser().absolute()
        name = (p.parent.name if p.name == 'runs' else p.name).replace('~', '-')
        base, i = name, 2
        while name in out:
            name, i = f'{base}-{i}', i + 1
        out[name] = p
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='dashboard', description=__doc__)
    p.add_argument('--runs', nargs='+', help='runs folders to show, default $LUTENS_DASHBOARD_RUNS or runs/')
    p.add_argument('--port', type=int, default=8321)
    args = p.parse_args(argv)
    paths = args.runs or [x for x in os.environ.get('LUTENS_DASHBOARD_RUNS', '').split(os.pathsep) if x]
    Handler.library = Library(sources(paths or [REPO / 'runs']))
    for name, path in Handler.library.sources.items():
        print(f'{"reading" if path.is_dir() else "MISSING"}  {name}: {path}')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Dashboard: http://localhost:{args.port}  (Ctrl+C stops it)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
