"""Serve the local, read-only browser camera probe; the page never uploads frames."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    if not 1<=args.port<=65535:parser.error('Port must be between 1 and 65535')
    assets=Path(__file__).resolve().parents[1]/'tools/camera-probe'
    handler=partial(SimpleHTTPRequestHandler,directory=str(assets))
    with ThreadingHTTPServer(('127.0.0.1',args.port),handler) as server:
        print(f'Open http://localhost:{args.port} in the same browser you use for Bodly.',flush=True)
        print('Click Start camera. Stop the camera in the page when finished; Ctrl+C stops this server.',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
