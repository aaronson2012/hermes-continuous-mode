"""Send one user message at a time. Hermes owns the conversation."""

import asyncio
import os
import signal
import sys
import uuid

RETRY_SECONDS = 3
ATTACH = "plugin.hermes-continuous-mode.attach"


def register(ctx):
    from .inference import attach, undo

    ctx.register_rpc("attach", attach)
    ctx.on_unload(undo.close)
    ctx.register_cli_command(
        "continuous", 'Send "Continue." after each Hermes turn.',
        lambda parser: parser.add_argument("--resume", metavar="SESSION_ID"),
        lambda args: asyncio.run(main(args.resume)),
    )


async def main(session):
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))
        await run(session, stop)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


async def wait_for_turn(client, session, admission, stop):
    """Check the committed result, including after reconnect or a missed event."""
    while not stop.is_set():
        receipt = await client.rpc("prompt.receipt", session_id=session,
                                   admission_id=admission, include_result=True)
        if receipt["status"] == "terminal":
            return receipt
        if receipt["status"] == "unknown":
            raise SystemExit(f"Unknown turn outcome. Check it with hermes --resume {session}")
        try:
            async with asyncio.timeout(1):
                while not stop.is_set():
                    event = await client.events.get()
                    if isinstance(event, Exception):
                        raise event
                    kind = event.get("params", {}).get("type")
                    if kind == "message.complete":
                        break
                    if kind in ("approval.request", "clarify.request"):
                        print(f"Input requested. Use hermes --resume {session}", file=sys.stderr)
        except TimeoutError:
            pass
    return None


async def retry(stop, reason):
    print(f"{reason} — retrying in {RETRY_SECONDS}s", file=sys.stderr, flush=True)
    try:
        await asyncio.wait_for(stop.wait(), RETRY_SECONDS)
    except TimeoutError:
        pass


async def open_session(client, session, creation):
    from hermes_cli.gateway_chat import shell_client_env

    if session:
        chat = await client.rpc("session.resume", session_id=session, omit_messages=True)
    else:
        chat = await client.rpc("session.create", source="cli", request_id=creation,
                                cwd=os.getcwd(), client_env=shell_client_env())
    session = chat["stored_session_id"]
    print(f"Session: {session}", file=sys.stderr, flush=True)
    if chat["queue_held"] or any(p["status"] == "unknown" for p in chat["pending"]):
        raise SystemExit(f"Session paused. Check it with hermes --resume {session}")
    if chat["prompts"]:
        print(f"Input requested. Use hermes --resume {session}", file=sys.stderr)
    return chat


async def run(session, stop):
    from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError, connect_gateway
    from hermes_cli.turn_exit import TRANSIENT_PROVIDER_REASONS

    # Reuse IDs across lost acknowledgements so a reconnect cannot duplicate work.
    creation = uuid.uuid4().hex
    input_id = admission = None
    while not stop.is_set():
        try:
            async with connect_gateway(sessions_only=True) as client:
                chat = await open_session(client, session, creation)
                session = chat["stored_session_id"]
                if not input_id and chat["pending"]:
                    admission = chat["pending"][-1]["admission_id"]

                while not stop.is_set():
                    # Fail closed if the gateway restarted or unloaded the plugin.
                    await client.rpc(ATTACH, session_id=session, subscription=chat["subscription_id"])
                    if not admission and not stop.is_set():
                        input_id = input_id or uuid.uuid4().hex
                        submitted = await client.rpc("prompt.submit", session_id=session,
                                                     input_id=input_id, text="Continue.")
                        admission = submitted["admission_id"]
                    receipt = await wait_for_turn(client, session, admission, stop)
                    if receipt is None:
                        if input_id and admission:  # never cancel somebody else's pending turn
                            await client.rpc("prompt.cancel", session_id=session, admission_id=admission)
                        return
                    admission = input_id = None
                    result = receipt.get("result") or {}
                    if text := result.get("final_response"):
                        print(text, flush=True)
                    if receipt["outcome"] in ("cancelled", "interrupted"):
                        return
                    if receipt["outcome"] != "completed" or result.get("failed"):
                        reason = result.get("failure_reason") or result.get("error") or "Turn failed"
                        if not result.get("failure_retryable", reason in TRANSIENT_PROVIDER_REASONS):
                            raise SystemExit(reason)
                        await retry(stop, reason)
        except GatewayRPCError as exc:
            if exc.unknown_method:
                raise SystemExit("Gateway lacks continuous mode. Check the plugin and restart Hermes.")
            if str(exc) not in {"busy", "draining", "storage_unavailable", "restarting"}:
                raise SystemExit(exc.data.get("detail") or str(exc)) from exc
            await retry(stop, exc)
        except (GatewayClientError, OSError, TimeoutError) as exc:
            await retry(stop, exc)
