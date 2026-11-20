# `commonsense_dbs.tools_api`

兼容 OpenAI / Gemini / MCP 的 `22` 个 JSON-Schema 工具注册表、调度器与严格 `allow_nan=False` 序列化器。

```python
from commonsense_dbs import (
    ENGINE_TOOL_SCHEMAS,
    invoke_engine_tool,
    list_engine_tools,
    to_json_safe,
)
```

## 智能体工具枚举、调用分发与安全 JSON 序列化

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`list_engine_tools`](../generated/commonsense_dbs.tools_api.list_engine_tools.md) | Return deep-copied JSON-Schema definitions for all 22 engine tools. |
| [`invoke_engine_tool`](../generated/commonsense_dbs.tools_api.invoke_engine_tool.md) | Execute a named engine processing tool and return JSON-safe output. |
| [`to_json_safe`](../generated/commonsense_dbs.tools_api.to_json_safe.md) | Recursively convert scientific Python containers to JSON-safe values. |

</div>
