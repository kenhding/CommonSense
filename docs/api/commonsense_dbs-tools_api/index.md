# `commonsense_dbs.tools_api`

OpenAI / Gemini / MCP JSON-Schema tool registry (`22` tools), dispatcher, and strict `allow_nan=False` serializer.

```python
from commonsense_dbs import (
    ENGINE_TOOL_SCHEMAS,
    invoke_engine_tool,
    list_engine_tools,
    to_json_safe,
)
```

## Agent Tool Discovery, Execution & JSON Serialization

<div class="cs-autosummary" markdown>

| Function / Method | Description |
|---|---|
| [`list_engine_tools`](../generated/commonsense_dbs.tools_api.list_engine_tools.md) | Return deep-copied JSON-Schema definitions for all 22 engine tools. |
| [`invoke_engine_tool`](../generated/commonsense_dbs.tools_api.invoke_engine_tool.md) | Execute a named engine processing tool and return JSON-safe output. |
| [`to_json_safe`](../generated/commonsense_dbs.tools_api.to_json_safe.md) | Recursively convert scientific Python containers to JSON-safe values. |

</div>
