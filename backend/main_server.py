import logging
import socket
import sys

import uvicorn

import config

config.use_utf8_stdout()  # before any print: banners contain emoji and Indic text

from institution import INSTITUTION  # noqa: E402

logging.basicConfig(level=logging.INFO)

# Quieten the noisiest third-party loggers so the pipeline's own prints
# (VAD state, RAG hits, latencies) stay readable in the terminal.
for noisy in ("httpx", "httpcore", "google_genai", "chromadb", "urllib3", "groq"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


def port_is_free(host: str, port: int) -> bool:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((probe_host, port)) != 0


if __name__ == "__main__":
    print(f"Starting {INSTITUTION.assistant_name} "
          f"({INSTITUTION.short_name} {INSTITUTION.assistant_tagline})...")

    # Fail loudly rather than binding alongside somebody else's server and
    # serving nothing -- on Windows two processes can both appear to listen,
    # and whichever bound first keeps answering.
    if not port_is_free(config.HOST, config.PORT):
        print(
            f"\n  Port {config.PORT} is already in use by another process.\n"
            f"  Set PORT in .env to something else, e.g. PORT={config.PORT + 1}\n"
        )
        sys.exit(1)

    uvicorn.run(
        "backend.web_server:app",
        host=config.HOST,
        port=config.PORT,
        log_level="warning",
        reload=False,
    )
