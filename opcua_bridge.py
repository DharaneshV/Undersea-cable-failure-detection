"""Forward validated OPC UA node values to a cable's live ingestion endpoint."""
import argparse
import asyncio
from datetime import datetime, timezone
import logging
import re

import httpx
from asyncua import Client
from asyncua.ua.uaerrors import UaError

from config import FEATURES, NORMAL_PROFILES


async def publish(http, url, reading):
    # Retry the identical timestamp if the response was lost after commit.
    while True:
        try:
            response = await http.post(url, json=reading)
            if response.status_code < 500:
                response.raise_for_status()
                return
            logging.warning("Ingestion returned %s, retrying", response.status_code)
        except httpx.TransportError as exc:
            logging.warning("Ingestion unavailable: %s", exc)
        await asyncio.sleep(2)


async def collect(endpoint, nodes, http, url, interval, domain):
    async with Client(url=endpoint, timeout=10) as client:
        handles = [client.get_node(node) for node in nodes.values()]
        while True:
            values = await client.read_values(handles)
            reading = dict(zip(nodes, values, strict=True))
            reading["timestamp"] = datetime.now(timezone.utc).isoformat()
            reading["cable_domain_id"] = domain
            await publish(http, url, reading)
            await asyncio.sleep(interval)


async def run(args, nodes):
    url = f"{args.api.rstrip('/')}/live/{args.cable}/readings"
    async with httpx.AsyncClient(timeout=60) as http:
        while True:
            try:
                await collect(args.endpoint, nodes, http, url, args.interval, args.domain)
            except (UaError, OSError, asyncio.TimeoutError) as exc:
                logging.warning("OPC UA connection lost: %s. Reconnecting in 5s", exc)
                await asyncio.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--cable", required=True)
    parser.add_argument("--node", action="append", required=True, metavar="FIELD=NODE_ID")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--domain", type=int, choices=range(10), default=0)
    args = parser.parse_args()
    if args.interval <= 0 or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.cable):
        parser.error("Use a positive interval and a cable ID containing letters, digits, - or _")
    mapping = {}
    for entry in args.node:
        key, _, value = entry.partition("=")
        if key not in FEATURES or not value or key in mapping:
            parser.error(f"Invalid or repeated node mapping: {entry}")
        mapping[key] = value
    if not set(NORMAL_PROFILES).issubset(mapping):
        parser.error("Map voltage, current, temperature and vibration")
    asyncio.run(run(args, mapping))
