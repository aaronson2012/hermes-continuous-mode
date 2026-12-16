# Hermes Continuous Mode

**Tell Hermes about your goals before enabling this plugin.** In a normal chat, explain what you're working toward, what matters most, and any boundaries. Ask Hermes to remember the important parts. Without that context, it has little direction.

The plugin runs one hidden session in the background. Keep chatting with Hermes normally as your priorities change.

## Install and enable

With your Hermes gateway running, install the plugin in the same profile you use for your chats.

```sh
hermes plugins install aaronson2012/hermes-continuous-mode --enable
```

That's it. You can close the terminal. If the gateway is offline, the plugin starts the next time the gateway starts. You can start it with `hermes gateway start`.

**Model and tool usage can incur costs continuously.** To stop, disable the plugin.

```sh
hermes plugins disable hermes-continuous-mode
```

To resume the same session, run `hermes plugins enable hermes-continuous-mode`.

## What Hermes receives

Ask “What did you work on in the background?” in a new chat. While enabled, the plugin gives Hermes the hidden session ID and the `session_search` call to read it. Hermes freezes system prompts, so existing chats keep their original instructions.

After each completed turn, including tools and memory review, the plugin repeats the same message it used to start.

> Each turn, check recent chats with session_search. Use updates, memory and prior progress to advance my goals. Follow my instructions and preferences. Work sequentially without subagents.

Keep Hermes' built-in `session_search` tool enabled for fresh lookups. The message asks for a search on every turn. The model decides whether to call the tool. Your instructions, memory, context compression, tool permissions and approvals still apply. If Hermes needs input, the gateway log shows how to open the session. Hidden sessions are still stored in Hermes history.

## Compatibility

Uses a local Hermes gateway with in-process plugins and sessions. Main and auxiliary inference share one slot across that gateway, so ordinary chats may briefly wait. Separate processes and external tools making their own model calls are outside this limit. Transient failures retry after three seconds. Permanent errors and uncertain outcomes stop the loop.

Tested with [Hermes at ae47e76](https://github.com/NousResearch/hermes-agent/commit/ae47e762547e0035d13645e7b0b342e933ada200). The plugin wraps internal request functions in memory to serialize inference. This requires direct installation from GitHub and may need updates if Hermes changes those functions. No extra packages or edits to Hermes are required.

Run `python test_continuous.py -v` in the Hermes Python environment to test with a temporary profile and local model stub.
