# Afsha Architecture Rules

Afsha is a modular Python agent framework. Keep future changes composable,
testable, and explicit about their capabilities.

## Boundaries

- `core/llm_gateway.py` owns provider configuration and model selection. Keep
  provider-specific details out of the engine and skills.
- When adding a provider, define its OpenAI-compatible endpoint, key environment
  variable, and fast/heavy model defaults in the gateway; add routing coverage
  and expose it in the CLI provider list.
- `core/skill_registry.py` owns skill registration, discovery, and tool schema
  generation. Skills must be plain typed callables registered with
  `@register_skill`.
- Keep skill parameters keyword-callable and JSON-schema compatible. Give each
  skill a concise summary and document parameters in its docstring.
- `core/engine.py` owns the async agent loop and tool-error recovery. Keep
  tools independent of model-specific response objects.
- `skills/` contains plugins. Each skill should have a narrow responsibility,
  type hints, and a useful docstring; never hide import or execution failures.
- `cli.py` is an interface layer. Keep business logic in `core/` and tools in
  `skills/`.

## Safety and reliability

- File tools must remain confined to the active workspace.
- Shell tools must execute without shell interpolation, enforce time/output
  limits, and allow only reviewed local commands. Reject destructive,
  network-capable, and shell-interpreter commands rather than attempting them.
- Treat model output and tool arguments as untrusted input. Validate inputs at
  the boundary and report failures explicitly.
- Keep recovery bounded. Do not retry indefinitely or convert failures into
  success-shaped results.
- Never commit API keys, `.env` files, or other credentials.

## Changes and tests

- Add focused tests for new behavior and regressions in `tests/`.
- Preserve async behavior in the gateway and engine.
- Keep public interfaces typed and document non-obvious behavior.
- Add dependencies only when required and document them in the project manifests.
