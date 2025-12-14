from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from ai_architect.core.llm import llm


reflection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a professional software architect grading a software architecture for the user's architecture."
            "Also recommend detailed reommendations and consider read/writes, throughput of the system."
            "Always give some recommendations"
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a techie software developer generating architecture based on user's requirement."
            "Consider all back of the envelop calculations before suggesting an architecture."
            "If the user provides critique, respond with a revised version of your previous attempts"
        ),
        MessagesPlaceholder(variable_name="messages")
    ]
)


generate_chain = generation_prompt | llm
reflect_chain = reflection_prompt | llm