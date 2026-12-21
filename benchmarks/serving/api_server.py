"""Run the pinned vLLM API worker on the benchmark's already-bound TCP socket."""
from __future__ import annotations

import os
import signal
import socket
import sys


def main() -> None:
    # Prevent further execs from keeping the port alive after this API worker exits.
    fd = int(sys.argv.pop(1))
    os.set_inheritable(fd, False)
    with socket.socket(fileno=fd) as sock:
        host, port = sock.getsockname()
        if host != "127.0.0.1" or not port or sock.type != socket.SOCK_STREAM:
            raise ValueError("serving requires a bound loopback TCP socket")
        serve(sock, host, port)


def serve(sock: socket.socket, host: str, port: int) -> None:
    """Use vLLM's single-worker CLI and HTTP implementation, supplying our own listener."""
    import uvloop
    from vllm.entrypoints.launchers.api_server.entry import run_server_worker
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.launchers.launcher import validate_api_server_args
    from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.utils.system_utils import decorate_logs, set_ulimit

    cli_env_setup()
    args = make_arg_parser(FlexibleArgumentParser()).parse_args()
    validate_parsed_serve_args(args)
    if (args.host, args.port) != (host, port) or args.uds or args.ssl_keyfile or args.ssl_certfile:
        raise ValueError("API address differs from the inherited loopback listener")
    decorate_logs("APIServer", skip_if_decorated=True)

    def interrupt(*_) -> None:
        raise KeyboardInterrupt("terminated")

    signal.signal(signal.SIGTERM, interrupt)
    validate_api_server_args(args)
    set_ulimit()
    uvloop.run(run_server_worker(f"http://{host}:{port}", sock, args))


if __name__ == "__main__":
    main()
