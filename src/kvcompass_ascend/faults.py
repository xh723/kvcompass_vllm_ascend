"""Loopback TCP fault relay for observability only; never proxies inference traffic."""

import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from .native_build import save_progress


class FaultRelay:
    def __init__(self, routes, control, status):
        # routes: (group, listen_port, target_host, target_port)
        self.routes, self.control, self.status_path = routes, Path(control), Path(status)
        ports = [r[1] for r in routes]
        if len(set(ports)) != len(ports) or any(p <= 0 or p > 65535 for p in ports):
            raise ValueError("relay listen ports must be distinct valid ports")
        self.blocked = {"events": False, "metrics": False}
        self.writers = {g: set() for g in self.blocked}
        self.servers, self.tasks = [], set()
        self.counters, self.revision = Counter(), 0
        self.last_error = None
        self.started_at = time.time()

    async def start(self):
        try:
            for group, port, host, target in self.routes:

                async def accept(reader, writer, group=group, host=host, target=target):
                    task = asyncio.current_task()
                    self.tasks.add(task)
                    try:
                        await self.forward(group, reader, writer, host, target)
                    finally:
                        self.tasks.discard(task)

                self.servers.append(await asyncio.start_server(accept, "127.0.0.1", port))
        except BaseException:
            await self.close()
            raise

    async def forward(self, group, reader, writer, host, target):
        remote = None
        pumps = []
        try:
            if self.blocked[group]:
                self.counters["refused_" + group] += 1
                return
            upstream, remote = await asyncio.wait_for(asyncio.open_connection(host, target), 3)
            self.writers[group].update((writer, remote))
            if self.blocked[group]:
                return
            self.counters["connected_" + group] += 1

            async def pump(source, destination):
                while data := await source.read(65536):
                    destination.write(data)
                    await destination.drain()

            pumps = [asyncio.create_task(pump(reader, remote)), asyncio.create_task(pump(upstream, writer))]
            await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        except (OSError, TimeoutError):
            self.counters["connection_error_" + group] += 1
        finally:
            for task in pumps:
                task.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
            for stream in (writer, remote):
                if stream is not None:
                    self.writers[group].discard(stream)
                    stream.close()
                    try:
                        await stream.wait_closed()
                    except OSError:
                        pass

    def poll(self):
        desired = {"events": False, "metrics": False}
        self.last_error = None
        try:
            data = json.loads(self.control.read_text(encoding="utf-8"))
            # Expiring injections fail open if the test process disappears.
            expires = data["expires_at"]
            if not isinstance(expires, (int, float)) or expires > time.time() + 120:
                raise ValueError("fault expires_at must be within 120 seconds")
            if expires > time.time():
                for group in desired:
                    if type(data.get(group)) is not bool:
                        raise ValueError("fault group flags must be boolean")
                    desired[group] = data[group]
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError) as exc:
            self.last_error = str(exc)
        if desired != self.blocked:
            self.revision += 1
            self.blocked = desired
            for group, block in desired.items():
                if block:
                    for writer in list(self.writers[group]):
                        writer.close()
        save_progress(self.status_path, self.snapshot())

    def snapshot(self):
        return {
            "kind": "observability_tcp_relay",
            "started_at": self.started_at,
            "updated_at": time.time(),
            "revision": self.revision,
            "blocked": self.blocked,
            "routes": [dict(group=g, listen=p, host=h, target=t) for g, p, h, t in self.routes],
            "control_file": str(self.control.resolve()),
            "counters": dict(self.counters),
            "last_error": self.last_error,
        }

    async def run(self):
        await self.start()
        try:
            while True:
                self.poll()
                await asyncio.sleep(0.1)
        finally:
            await self.close()

    async def close(self):
        for server in self.servers:
            server.close()
        await asyncio.gather(*(s.wait_closed() for s in self.servers))
        for group in self.writers.values():
            for writer in list(group):
                writer.close()
        for task in list(self.tasks):
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
