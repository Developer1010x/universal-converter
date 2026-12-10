# Universal Converter: design

## Flow

```mermaid
flowchart LR
    CLI[CLI or convert_file] --> R[registry]
    R -->|direct pair| C[one converter]
    R -->|breadth-first search| P[pipeline]
    P --> T[temporary files]
    T --> C
    C --> O[output file]
```

## Parts

| Path (under `src/universal_converter/`) | Responsibility |
|---|---|
| `__init__.py` | public functions and the command line |
| `registry.py` | discovery of converters, priority and route planning |
| `pipeline.py` | running a route and cleaning up |
| `converters/` | one module per family of formats |
| `utils/platform.py` | finding and running external programs |

## Decisions and trade-offs

- Converters form a graph: new pairs appear through chaining, but each hop can lose detail.
- Breadth-first search gives the fewest hops, which is not always the highest quality.
- Routes are limited to three hops by default.
- Imports are lazy, so a missing package is reported at use or by `--doctor`, not at start-up.
