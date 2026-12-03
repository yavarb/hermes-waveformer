# hermes-waveformer

[Waveformer AI](https://waveformer.ai) model provider plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

Serves open-weight frontier models over an OpenAI-compatible Chat Completions API (`https://api.waveformer.ai/v1`) with strict Zero Data Retention:

- **`waveformer/kimi-k3.1-pro`** — 1M context window (`1,048,576` tokens), full tool calling, strict ZDR, `$1.00 / $5.00` per 1M tokens (`$0.10` cached input).
- **`waveformer/deepseek-v4.1-flash`** — 512K context window (`524,288` tokens), `$0.02 / $0.18` per 1M tokens (`$0.005` cached input); configured as the default auxiliary model for lightweight side tasks.

## Installation

### From the Hermes Plugin Catalog

```bash
hermes plugins install waveformer
```

### Configuration

1. Create an API key at [waveformer.ai/console](https://waveformer.ai/console).
2. Set `WAVEFORMER_API_KEY` in `~/.hermes/.env`:

```bash
hermes config set WAVEFORMER_API_KEY wf_live_...
```

3. Select Waveformer interactively with `hermes model` or run directly:

```bash
hermes --provider waveformer --model waveformer/kimi-k3.1-pro
```

## Privacy & Disclosure

- Registers one model provider profile (`waveformer`) at import and nothing else (no tools, hooks, middleware, shell commands, or local file access).
- Chat requests (prompts, history, tool calls) are sent directly by Hermes to `https://api.waveformer.ai/v1` (or `WAVEFORMER_BASE_URL`) using `WAVEFORMER_API_KEY`.
- Waveformer enforces strict Zero Data Retention (prompts and completions are never logged or used for training; see [waveformer.ai/zdr](https://waveformer.ai/zdr)).
- The plugin itself only makes an unauthenticated `GET /v1/models` call (cached 10 minutes) to populate the live model picker and exact context/output limits.

## License

MIT
