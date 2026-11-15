"""Demo 8 · Chat API: stream the model to a chat UI, with the reasoning trace and speed per reply.

uv run demos/08_chat.py
uv run demos/08_chat.py --port 8080 --system "Answer like a patient senior engineer."

Then start the UI (the Hearth repo) with `npm run dev`; it proxies /api to this server.
"""

import argparse

from nemolab.chat import serve
from nemolab.show import bold, connect, dim

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this machine only)")
parser.add_argument("--port", type=int, default=8000, help="port to listen on (default: 8000)")
parser.add_argument("--system", help="a system prompt prepended to every conversation")
args = parser.parse_args()

llm = connect()
server = serve(llm, args.host, args.port, args.system)
base = f"http://{args.host}:{server.server_port}"
print(bold(f"\nChat API on {base}/api") + dim("  (POST /api/chat, GET /api/info · Ctrl+C to stop)"))
try:
    server.serve_forever()
except KeyboardInterrupt:
    print(dim("\nstopped"))
finally:
    server.server_close()
