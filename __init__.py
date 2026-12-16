"""One hidden conversation, owned by the Hermes gateway."""

import asyncio
import logging
import os
import sys
import threading
import uuid
from contextvars import copy_context

log = logging.getLogger(__name__)
REQUEST_ID = "hermes-continuous-mode"
MESSAGE = (
    "Each turn, check recent chats with session_search. Use updates, memory and "
    "prior progress to advance my goals. Follow my instructions and preferences. "
    "Work sequentially without subagents."
)
RETRY_SECONDS = 3


def register(ctx):
    # Hermes also loads plugins in CLI processes and during discovery.
    if os.environ.get("_HERMES_GATEWAY") != "1" or "gateway.run" not in sys.modules:
        return
    from gateway.owner_identity import host_owner_subject
    from hermes_constants import get_hermes_home
    from persistence.authority.bindings import local_session_id
    from .inference import install

    # Use Hermes' own ID so even a chat opened during startup gets the right prompt.
    session = local_session_id(str(get_hermes_home().resolve()), host_owner_subject(), REQUEST_ID)
    ctx.register_system_prompt_section(
        "continuous-mode", f'Continuous mode enabled. Review background work with session_search(session_id="{session}").'
    )
    stop = threading.Event()
    ctx.on_unload(install().close)
    ctx.on_unload(stop.set)
    threading.Thread(target=copy_context().run, args=(asyncio.run, background(stop)),
                     name="hermes-continuous-mode", daemon=True).start()


async def background(stop):
    from gateway.session_authorities import active_authority
    from gateway.session_contract import SessionRef
    from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError, connect_gateway
    from hermes_cli.gateway_runtime import discover_gateway_endpoint
    from hermes_constants import get_hermes_home

    # Reuse IDs across lost acknowledgements so reconnecting cannot duplicate work.
    input_id = admission = None
    while not stop.is_set():
        # Registration precedes startup. Only dial this gateway, never spawn one.
        runner = getattr(sys.modules.get("gateway.run_api"), "_ACTIVE_RUNNER", None)
        if not runner or not runner._running or runner._draining:
            await asyncio.sleep(0.5)
            continue
        try:
            gateway = discover_gateway_endpoint(get_hermes_home())
            if gateway.state != "ready":
                await asyncio.sleep(1)
                continue
            async with connect_gateway(endpoint=gateway.endpoint) as client:
                # The same creation request resumes the same conversation after restart.
                chat = await client.rpc("session.create", source="tool", hidden=True,
                                        request_id=REQUEST_ID, follow_profile_config=True)
                session = chat["stored_session_id"]
                log.info("Continuous mode session %s", session)
                if chat["queue_held"] or any(p["status"] == "unknown" for p in chat["pending"]):
                    log.warning("Continuous mode paused. Check hermes --resume %s", session)
                    return
                if chat["prompts"]:
                    log.warning("Input requested. Use hermes --resume %s", session)
                if not input_id and chat["pending"]:
                    admission = chat["pending"][-1]["admission_id"]

                authority = active_authority(runner)
                ref = SessionRef(authority.profile_id, session)
                while not stop.is_set() and runner._running and not runner._draining:
                    if not admission:
                        # A new turn would preempt Hermes' memory review.
                        review = getattr(authority.agent(ref), "_background_review_run", None)
                        if review and not review.request_done.is_set():
                            await asyncio.sleep(0.1)
                            continue
                        input_id = input_id or uuid.uuid4().hex
                        ack = await client.rpc("prompt.submit", session_id=session,
                                               input_id=input_id, text=MESSAGE)
                        admission = ack["admission_id"]
                    if not await wait_for_turn(client, session, admission, stop, owned=bool(input_id)):
                        return
                    admission = input_id = None
        except GatewayRPCError as exc:
            if str(exc) not in {"busy", "draining", "runtime_draining", "storage_unavailable", "restarting"}:
                log.error("Continuous mode stopped: %s %s", exc, exc.data.get("detail", ""))
                return
        except (GatewayClientError, OSError, TimeoutError) as exc:
            log.warning("Continuous mode disconnected: %s", exc)
        except Exception:
            log.exception("Continuous mode stopped")
            return
        await asyncio.to_thread(stop.wait, RETRY_SECONDS)


async def wait_for_turn(client, session, admission, stop, *, owned):
    """Only Hermes' committed turn result permits the next message."""
    from hermes_cli.turn_exit import TRANSIENT_PROVIDER_REASONS

    while not stop.is_set():
        receipt = await client.rpc("prompt.receipt", session_id=session,
                                   admission_id=admission, include_result=True)
        if receipt["status"] == "terminal":
            result = receipt.get("result") or {}
            if receipt["outcome"] == "completed" and not result.get("failed"):
                return True
            reason = result.get("failure_reason") or receipt["outcome"]
            if not result.get("failure_retryable", reason in TRANSIENT_PROVIDER_REASONS):
                log.warning("Continuous mode stopped: %s", reason)
                return False
            log.warning("Continuous mode retrying in %ss: %s", RETRY_SECONDS, reason)
            return not await asyncio.to_thread(stop.wait, RETRY_SECONDS)
        if receipt["status"] == "unknown":
            raise RuntimeError(f"Unknown turn outcome. Check hermes --resume {session}")
        try:
            async with asyncio.timeout(0.5):
                while not stop.is_set():
                    event = await client.events.get()
                    if isinstance(event, Exception):
                        raise event
                    kind = event.get("params", {}).get("type")
                    if kind == "message.complete":
                        break
                    if kind in ("approval.request", "clarify.request"):
                        log.warning("Input requested. Use hermes --resume %s", session)
        except TimeoutError:
            pass
    if owned:
        await client.rpc("prompt.cancel", session_id=session, admission_id=admission)
    return False
