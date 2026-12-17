"""Try the trained router on your own prompts.

    python scripts/route.py "What's the capital of Australia?"
    python scripts/route.py            # interactive: type prompts, empty line to quit
"""

import argparse
import time

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.router import Router


# ---- show() --------------------------------------------------------------------------------------
# What it does: Routes one prompt and prints the decision, the reason, the time taken and all label
#               probabilities.
# Used by: inside this file: main()
def show(router: Router, text: str) -> None:
    t0 = time.perf_counter()
    d = router.route(text)
    ms = (time.perf_counter() - t0) * 1e3
    probs = "  ".join(f"{k}={v:.2f}" for k, v in d.probs.items())
    print(f"-> {d.route.upper()}{' + RAG' if d.use_rag else ''}  ({d.reason}, {ms:.2f} ms)\n   {probs}")


# ---- main() --------------------------------------------------------------------------------------
# What it does: Routes the prompts given on the command line, or asks for prompts interactively.
# Used by: runs when you start `python scripts\route.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="*")
    ap.add_argument("--router-dir", default="artifacts/router")
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    router = Router.from_dir(resolve(args.router_dir), int8=not args.fp32)
    if args.prompt:
        show(router, " ".join(args.prompt))
        return
    while True:
        try:
            text = input("prompt> ").strip()
        except EOFError:
            break
        if not text:
            break
        show(router, text)


if __name__ == "__main__":
    main()
