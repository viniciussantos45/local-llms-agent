import sys
from router.pipeline import run_query

BANNER = """\
╔══════════════════════════════════════════╗
║       local-llms-agent  v1.0             ║
║  Models: llama3.2:3b  |  qwen3.5:2b     ║
║  Type 'exit' or Ctrl+C to quit          ║
╚══════════════════════════════════════════╝"""

SEPARATOR = "─" * 50


def main() -> None:
    print(BANNER)
    print()

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye.")
            sys.exit(0)

        if not query:
            continue

        if query.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            sys.exit(0)

        print()
        try:
            state = run_query(query)
            print(state["formatted_output"])
        except Exception as e:
            print(f"[Error] Pipeline failed: {e}")

        print(SEPARATOR)
        print()


if __name__ == "__main__":
    main()
