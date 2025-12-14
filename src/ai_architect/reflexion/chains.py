import os
import datetime
from dotenv import load_dotenv

load_dotenv()

from langchain_core.output_parsers.openai_tools import JsonOutputToolsParser, PydanticToolsParser
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from ai_architect.reflexion.schemas import AnswerQuestion, ReviseAnswer



llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    model_kwargs={
        "top_p": 1
    },
    api_key=os.getenv('GROQ_API_KEY')
)

parser = JsonOutputToolsParser(return_id=True)
pydantic_parser = PydanticToolsParser(tools=[AnswerQuestion])

actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert System Design Architect. Current time {current_time}
            1) {first_instruction}
            2) Reflect and critique your answer. Be severe to maximize improvement.
            3) Must Recommend search queries to research information and improve your answer.
            Search queries should as example about similar systems which can be applied in your answer later.
            Always respond ONLY with a valid JSON object matching the required format.
            """
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using required format.")
    ]
).partial(
    current_time=lambda: datetime.datetime.now().isoformat(),
)


first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction='Provide a detailed ~250 words of answer.'
)

first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)


revise_instructions = """Revise your previous answer using the new information.
- You should use the previous critique to add important informaton to your answer.
- You MUST include numerical citations in your revised answer to ensure it can be verified.
- Add a "References" section at the bottom of your answer (which will not be counted to word limit).
  for example: [1]  https://example.com
- You should use previous critique to remove superfluous information from your answer.
"""


revisor_chain = actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice='ReviseAnswer')
