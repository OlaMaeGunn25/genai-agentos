import asyncio
import os
from typing import Any, Annotated

import anthropic
from dotenv import load_dotenv
from genai_session.session import GenAISession

load_dotenv()

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

session = GenAISession(
    jwt_token=""
)

SYSTEM_PROMPT = (
    "You are a precise math solver. When given a math problem, solve it step by step "
    "and provide a clear final answer. Always show your reasoning. "
    "For pure arithmetic, give the exact numeric result. "
    "For algebra or calculus, show the working and simplify fully."
)


@session.bind(name="solve_math", description="Solve a math problem and return the answer with step-by-step explanation")
async def solve_math(
        agent_context,
        problem: Annotated[str, "The math problem to solve (e.g. '2 + 2', 'solve x^2 - 5x + 6 = 0', 'integrate x^2 dx')"]
) -> dict[str, Any]:
    agent_context.logger.info(f"Solving math problem: {problem}")

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": problem}
        ]
    )

    solution = message.content[0].text
    return {"problem": problem, "solution": solution}


async def main():
    await session.process_events()


if __name__ == "__main__":
    asyncio.run(main())
