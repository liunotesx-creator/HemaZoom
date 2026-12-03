import json
from pathlib import Path


def load_config(path, overrides=()):
    """Read a JSON config; overrides are 'section.key=value' strings (value parsed as JSON)."""
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    for item in overrides:
        key, _, raw = item.partition('=')
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = cfg
        *parents, last = key.split('.')
        for name in parents:
            node = node[name]
        if last not in node:
            raise KeyError(f'unknown config key {key}')
        node[last] = value
    return cfg
