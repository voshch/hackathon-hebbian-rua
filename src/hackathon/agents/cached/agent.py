"""Simple, with a cached procedure from earlier successful runs put in front of each instruction."""

from hackathon import procedures
from hackathon.agents.simple.agent import Simple


class Cached(Simple):
    """Look the instruction up in kb/procedures/, run it, then re-extract from every transcript."""

    async def solve(self, task: str) -> None:
        gemini = self.context.gemini
        calls, thinking = gemini.calls, gemini.tokens["thinking"]
        found = procedures.lookup(task)
        if found is None:
            print("procedure: none, reasoning from scratch", flush=True)
            prompt = task
        else:
            procedure, similarity = found
            header = procedure.header
            print(
                f"procedure: {procedure.path.name} ({header['successes']}/"
                f"{header['tries']} worked, match {similarity:.2f})",
                flush=True,
            )
            prompt = "\n".join(
                [procedures.grounding(procedure), "", procedures.INSTRUCTION + task]
            )
        try:
            await super().solve(prompt)
        finally:
            print(
                f"this instruction: {gemini.calls - calls} Gemini calls, "
                f"{gemini.tokens['thinking'] - thinking} thinking tokens",
                flush=True,
            )
            name = procedures.key(task)
            for procedure, status in procedures.extract():
                if procedure.path.stem == name:
                    header = procedure.header
                    print(
                        f"procedure: {procedure.path.name} now {header['successes']}/"
                        f"{header['tries']} ({status})",
                        flush=True,
                    )
