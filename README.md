# Hermes Continuous Mode

Run one [Hermes Agent](https://github.com/NousResearch/hermes-agent) session until you stop it. The first message is `Continue.` and every subsequent message is identical. Hermes finishes the entire turn, including tool calls, before the plugin sends the next message.

## Install and run

With Hermes configured for your model, run these commands from your project directory.

```sh
hermes plugins install aaronson2012/hermes-continuous-mode --enable
hermes continuous
```

If an existing gateway hasn't loaded the plugin, restart it with `hermes gateway restart` before starting the loop.

The command prints a session ID and each final response. **Ctrl+C** or **SIGTERM** stops the loop and requests cancellation of its current turn. To continue an existing conversation, use its ID.

```sh
hermes continuous --resume SESSION_ID
```

- Hermes keeps your instructions, working context, history, compression, memory and tools. To start with a specific task, give it to Hermes in a normal session first, then resume that session here.
- The plugin never answers approval or clarification prompts. If Hermes needs input, use `hermes --resume SESSION_ID` in another terminal.
- After Hermes exhausts its own retries, the plugin waits three seconds on transient failures. It reuses request IDs after disconnects. Permanent failures and uncertain turn outcomes stop the loop.
- There is no turn or spending limit. Model usage continues until you stop it.

## Compatibility

Use a local Hermes gateway with in-process sessions and plugins. Only one continuous run can attach per gateway. While attached, the gateway serializes Hermes' main and auxiliary model requests, including streams. Other sessions on that gateway can wait behind them. Separate processes and third-party tools making their own API calls are outside this limit.

Tested with [Hermes at ae47e76](https://github.com/NousResearch/hermes-agent/commit/ae47e762547e0035d13645e7b0b342e933ada200) and Python 3.14. Hermes' auxiliary hooks are observational. To enforce the limit, the plugin wraps internal request functions in memory. It edits no Hermes files and adds no dependencies. These private APIs can change across releases, and the community catalog validator rejects such wrappers. Install directly from GitHub.

## Test

Run `python test_continuous.py -v` in the Hermes Python environment. The tests use a temporary profile, a real gateway and a local model stub. No provider key is needed.
