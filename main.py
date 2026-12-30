"""Command line entry point for the voice support agent demo.

Without arguments this runs the scripted demo conversation.  With
``--interactive`` it reads utterances from the terminal instead, so the
agent can be tried out by typing what a caller would say.  Typing
``waterfall`` shows the latency breakdown for the previous turn and
``quit`` ends the session.
"""

import argparse

from agent import VoiceAgent, main as run_demo


def run_interactive():
    """Read utterances from stdin and print the agent's replies."""
    agent = VoiceAgent()
    print("Voice support agent. Type an utterance, 'waterfall', or 'quit'.")
    while True:
        try:
            line = input("You: ").strip()
        except EOFError:
            print()
            break
        if not line:
            continue
        if line.lower() in ("quit", "exit"):
            break
        if line.lower() == "waterfall":
            print(agent.waterfall())
            continue
        result = agent.handle(line)
        print("Agent: {}".format(result["reply"]))
        print("  tool={} state={}".format(result["tool"], result["state"]))


def main():
    parser = argparse.ArgumentParser(description="Streaming voice support agent demo")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="type utterances interactively instead of running the demo",
    )
    args = parser.parse_args()
    if args.interactive:
        run_interactive()
    else:
        run_demo()


if __name__ == "__main__":
    main()
