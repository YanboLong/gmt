#!/usr/bin/env python3
"""Open an interactive DLC pod shell using the existing aliyun CLI credentials.

Usage: python3 dlc_scripts/terminal.py JOB_ID [--pod worker-0]
Protocol: https://help.aliyun.com/zh/pai/developer-reference/api-pai-dlc-2020-12-03-getwebterminal
"""

import argparse
import asyncio
import codecs
import json
import os
import signal
import subprocess
import sys
import termios
import tty


async def terminal(url):
    import websockets

    async with websockets.connect(url, open_timeout=20) as ws:
        fd = sys.stdin.fileno()
        original = termios.tcgetattr(fd)
        loop = asyncio.get_running_loop()
        outgoing = asyncio.Queue()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        def resize():
            size = os.get_terminal_size(fd)
            outgoing.put_nowait({"operation": "resize", "cols": size.columns, "rows": size.lines})

        def read_input():
            data = os.read(fd, 4096)
            # Ctrl+] disconnects locally; Ctrl+C is forwarded to the remote shell.
            if not data or b"\x1d" in data:
                outgoing.put_nowait(None)
            else:
                outgoing.put_nowait({"operation": "stdin", "data": decoder.decode(data)})

        async def send():
            while (message := await outgoing.get()) is not None:
                await ws.send(json.dumps(message))

        async def receive():
            try:
                async for message in ws:
                    payload = json.loads(message)
                    if payload.get("operation") == "stdout":
                        sys.stdout.write(payload.get("data", ""))
                        sys.stdout.flush()
            except websockets.exceptions.ConnectionClosed:
                # DLC may close without a WebSocket close frame after shell exit.
                return

        tasks = []
        try:
            tty.setraw(fd)
            loop.add_reader(fd, read_input)
            loop.add_signal_handler(signal.SIGWINCH, resize)
            resize()
            outgoing.put_nowait({"operation": "stdin", "data": "\r"})
            tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            loop.remove_reader(fd)
            loop.remove_signal_handler(signal.SIGWINCH)
            termios.tcsetattr(fd, termios.TCSADRAIN, original)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            print("\r\n已断开 DLC 终端连接。", flush=True)


def main():
    parser = argparse.ArgumentParser(description="进入 DLC 容器；Ctrl+] 断开连接。")
    parser.add_argument("job_id")
    parser.add_argument("--pod", default="master-0", help="master-0、worker-0/1/2 或完整 Pod ID")
    parser.add_argument("--region", default="cn-shenzhen")
    parser.add_argument("--profile", help="可选：aliyun CLI Profile")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("请在交互式终端中运行此命令")
    try:
        import websockets  # noqa: F401
    except ImportError:
        parser.exit(1, "缺少依赖，请安装：python3 -m pip install websockets\n")

    pod = args.pod if args.pod.startswith(args.job_id + "-") else f"{args.job_id}-{args.pod}"
    command = ["aliyun", "pai-dlc", "GetWebTerminal", "--region", args.region,
               "--JobId", args.job_id, "--PodId", pod, "--IsShared", "true"]
    if args.profile:
        command.extend(["--profile", args.profile])
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        if result.returncode:
            parser.exit(1, result.stderr or "获取 DLC 终端失败\n")
        # The one-use URL contains a short-lived credential; never print or save it.
        url = json.loads(result.stdout)["WebTerminalUrl"]
        print(f"连接 {pod}；Ctrl+] 断开，exit 退出当前 Shell。", flush=True)
        asyncio.run(terminal(url))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        # WebSocket exceptions may contain the credential-bearing URL.
        print(f"连接失败（{type(exc).__name__}）；请检查任务状态、网络与 CLI 权限。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
