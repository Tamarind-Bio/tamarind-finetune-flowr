# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/FLOWR-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| FLOWR (jule-c/flowr_root) | MIT, Copyright (c) 2025-2026 Julian Cremer | https://github.com/jule-c/flowr_root | licence text in `third_party/FLOWR-LICENSE-MIT.txt` |
| `flowr_vis/` (part of upstream) | restrictive source-available licence | upstream repository | deleted from the image and never in this repository |
| FLOWR checkpoints | NOT STATED | upstream | OPEN |
