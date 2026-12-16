"""Serialize actual provider work inside the gateway, including background calls."""

import asyncio
from contextlib import ExitStack, closing
from functools import wraps
from threading import Lock

_slot = Lock()


def serialized(call):
    @wraps(call)
    def invoke(*args, **kwargs):
        # MoA is a facade. Its actual providers enter through the auxiliary paths.
        first = args[0] if args else kwargs.get("agent")
        agent = getattr(first, "agent", first)
        if getattr(agent, "provider", None) == "moa":
            return call(*args, **kwargs)
        with _slot:
            if getattr(agent, "_interrupt_requested", False):
                raise InterruptedError("Interrupted while waiting for inference")
            return call(*args, **kwargs)
    return invoke


def serialized_stream(call):
    """The auxiliary streaming API hands consumption to its caller."""
    @wraps(call)
    def invoke(*args, **kwargs):

        def chunks():
            with _slot:
                stream = call(*args, **kwargs)
                if hasattr(stream, "choices"):  # adapter already consumed it
                    return stream
                with closing(stream):
                    yield  # open now, keeping the slot until exhaustion or close()
                    for chunk in stream:
                        yield chunk

        iterator = chunks()
        try:
            next(iterator)
        except StopIteration as done:
            return done.value
        return iterator
    return invoke


def serialized_async(call):
    @wraps(call)
    async def invoke(*args, **kwargs):
        # No blocking the event loop, and no orphaned acquire if cancelled.
        while not _slot.acquire(blocking=False):
            await asyncio.sleep(0.02)
        # Some async adapters run a synchronous SDK in a thread. Cancelling
        # its waiter does not stop that request or free its slot.
        task = asyncio.create_task(call(*args, **kwargs))
        task.add_done_callback(lambda _: _slot.release())
        return await asyncio.shield(task)
    return invoke


def install():
    from agent import auxiliary_client as aux, auxiliary_stream_recovery, chat_completion_helpers as main
    from agent import native_manual_compaction
    from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer

    # Hooks only observe attempts. Wrap the worker that consumes each response
    # so an interrupted caller cannot release the slot while its worker runs.
    with ExitStack() as stack:
        def wrap(owner, name, decorator=serialized):
            original = getattr(owner, name)
            setattr(owner, name, decorator(original))
            stack.callback(setattr, owner, name, original)

        wrap(main._StreamingCall, "_call_wire")
        wrap(main._BedrockStream, "_worker")
        wrap(main, "_dispatch_nonstreaming_api_request")
        wrap(native_manual_compaction, "try_native_manual_compaction")
        wrap(PromptCacheWarmer, "_send_with")
        wrap(aux, "_create_with_progress")
        wrap(aux, "_acreate_with_progress", serialized_async)
        wrap(auxiliary_stream_recovery, "open_stream_with_pool_recovery", serialized_stream)
        return stack.pop_all()
