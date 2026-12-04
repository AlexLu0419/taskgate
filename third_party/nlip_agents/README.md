# nlip_agents (vendored)

`nlip_agents/` is an unmodified copy of the `nlip_agents` package from
https://github.com/nlip-project/nlip_agents at commit
`dbda9b72271bf1696fb9ea5712dd0d7edbd6ea8f`, under the Apache License 2.0 (`LICENSE`).

Why it is vendored: the package is not on PyPI, and the upstream repository can't be installed
from git as-is. Its `pyproject.toml` points `nlip-sdk` at a sibling checkout (`../nlip_sdk`), and
its root holds loose `run_*.py` scripts next to the package, which setuptools refuses to build.
Only `pyproject.toml` here is ours; it installs the package and takes `nlip-sdk` from PyPI.

TaskGate never edits these sources. It guards agents built from them by registering guarded tools
and serving them through its own `SessionManager` subclass (`taskgate/nlip_adapter/`).

To check the copy against upstream:

```bash
git clone https://github.com/nlip-project/nlip_agents /tmp/nlip_agents
git -C /tmp/nlip_agents checkout dbda9b72271bf1696fb9ea5712dd0d7edbd6ea8f
diff -r /tmp/nlip_agents/nlip_agents third_party/nlip_agents/nlip_agents
```
