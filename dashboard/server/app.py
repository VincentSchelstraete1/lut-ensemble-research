"""Local read-only web server: a JSON API and the built pages. Standard library only."""
import argparse
import errno
import hashlib
import json
import mimetypes
import os
import shlex
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .index import REPO, Library

MAX_CURVES = 60


class Handler(BaseHTTPRequestHandler):
    library = None
    pages = REPO / 'dashboard/web/dist'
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


def folders(chosen=None, repo=REPO):
    """--runs, else $LUTENS_DASHBOARD_RUNS, else dashboard/folders.txt, else runs/ in this repository."""
    if chosen:
        return chosen
    listed = [x for x in os.environ.get('LUTENS_DASHBOARD_RUNS', '').split(os.pathsep) if x]
    if not listed and (repo / 'dashboard/folders.txt').is_file():
        lines = (repo / 'dashboard/folders.txt').read_text().splitlines()
        listed = [repo / Path(x.strip()).expanduser() for x in lines if x.strip() and not x.startswith('#')]
    return listed or [repo / 'runs']


def main(argv=None, prog='python3 -m dashboard'):
    p = argparse.ArgumentParser(prog=prog, allow_abbrev=False,
                                description='Show experiments in the browser. Reads files only, on this computer only.')
    p.add_argument('--runs', nargs='+', metavar='FOLDER', help='runs folders to show, default '
                   '$LUTENS_DASHBOARD_RUNS, then the folders listed in dashboard/folders.txt, then runs/')
    p.add_argument('--port', type=int, default=8321, help='default 8321')
    p.add_argument('--no-open', action='store_true', help='do not open the browser')
    args = p.parse_args(argv)
    if not (Handler.pages / 'index.html').is_file():
        web = shlex.quote(str(REPO / 'dashboard/web'))
        sys.exit('The dashboard pages are not built yet. This needs Node.js 20.19 or newer. Run once:\n\n'
                 f'  npm --prefix {web} ci\n  npm --prefix {web} run build\n\nThen start the dashboard again.')
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        sys.exit(f'Port {args.port} is in use, perhaps by a dashboard that is already running: '
                 f'http://localhost:{args.port}\nTo start another one, pass --port {args.port + 1}.')
    Handler.library = Library(sources(folders(args.runs)))
    for name, path in Handler.library.sources.items():
        print(f'{"reading" if path.is_dir() else "MISSING"}  {name}: {path}')
    url = f'http://localhost:{server.server_port}'
    print(f'Dashboard: {url}  (Ctrl+C stops it)', flush=True)
    try:
        if not args.no_open:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nDashboard stopped.')
    finally:
        server.server_close()
