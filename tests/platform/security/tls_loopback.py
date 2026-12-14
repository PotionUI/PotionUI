import contextlib
import http.server
import os
import ssl
import tempfile
import threading

from src.platform.security.worker_tls import WorkerTls


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        return


@contextlib.contextmanager
def serve_tls(tls: WorkerTls):
    with tempfile.TemporaryDirectory() as directory:
        certfile = os.path.join(directory, "cert.pem")
        keyfile = os.path.join(directory, "key.pem")
        with open(certfile, "w") as handle:
            handle.write(tls.certificate_pem)
        with open(keyfile, "w") as handle:
            handle.write(tls.private_key_pem)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile, keyfile)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
