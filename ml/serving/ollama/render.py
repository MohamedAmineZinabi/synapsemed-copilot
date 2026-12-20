"""Render an Ollama Modelfile template with pinned, reproducible parameters.

uv run python -m ml.serving.ollama.render --base-model qwen2.5:3b --out build/Modelfile
"""

from __future__ import annotations

import argparse
from pathlib import Path
from string import Template

TEMPLATE_DIR = Path(__file__).parent
DEFAULTS = {"SEED": "42", "NUM_CTX": "4096", "NUM_PREDICT": "1024"}


def render(template: str = "Modelfile.base.tmpl", **values: str) -> str:
    """Substitute ${VARS}; raises KeyError if any placeholder is left unfilled."""
    text = (TEMPLATE_DIR / template).read_text(encoding="utf-8")
    return Template(text).substitute({**DEFAULTS, **values})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render an Ollama Modelfile template.")
    parser.add_argument("--template", default="Modelfile.base.tmpl")
    parser.add_argument("--base-model", required=True, help="Installed Ollama tag, e.g. qwen2.5:3b")
    parser.add_argument("--tag", default="qwen2.5-3b")
    parser.add_argument("--seed", default=DEFAULTS["SEED"])
    parser.add_argument("--num-ctx", default=DEFAULTS["NUM_CTX"])
    parser.add_argument("--num-predict", default=DEFAULTS["NUM_PREDICT"])
    parser.add_argument("--out", type=Path, default=None, help="Write to file (else stdout).")
    args = parser.parse_args(argv)

    text = render(
        args.template,
        BASE_MODEL=args.base_model,
        TAG=args.tag,
        SEED=str(args.seed),
        NUM_CTX=str(args.num_ctx),
        NUM_PREDICT=str(args.num_predict),
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
