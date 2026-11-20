# `commonsense_dbs.tools_api`

OpenAI- / Gemini- / MCP-kompatible JSON-Schema-Tool-Registry (`22` Tools), Dispatcher und `allow_nan=False`-Serialisierer.

```python
from commonsense_dbs import (
    ENGINE_TOOL_SCHEMAS,
    invoke_engine_tool,
    list_engine_tools,
    to_json_safe,
)
```

## Tool-Abfrage, Ausführung & JSON-Serialisierung

<div class="cs-autosummary" markdown>

| Funktion / Methode | Kurzbeschreibung |
|---|---|
| [`list_engine_tools`](../generated/commonsense_dbs.tools_api.list_engine_tools.md) | Return deep-copied JSON-Schema definitions for all 22 engine tools. |
| [`invoke_engine_tool`](../generated/commonsense_dbs.tools_api.invoke_engine_tool.md) | Execute a named engine processing tool and return JSON-safe output. |
| [`to_json_safe`](../generated/commonsense_dbs.tools_api.to_json_safe.md) | Recursively convert scientific Python containers to JSON-safe values. |

</div>
