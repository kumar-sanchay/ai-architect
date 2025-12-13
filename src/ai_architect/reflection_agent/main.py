from dotenv import load_dotenv
from typing import TypedDict, Annotated

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from ai_architect.reflection_agent.chains import generate_chain, refelect_chain


class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


REFLECT = 'reflect'
GENERATE = 'generate'


def generation_node(state: MessageGraph):
    return {"messages": [generate_chain.invoke({"messages": state['messages']})]}


def reflection_node(state: MessageGraph):
    reflection_res = refelect_chain.invoke({"messages": state['messages']})
    return {'messages': [HumanMessage(content=reflection_res.content)]}


def should_continue(state: MessageGraph):
    if len(state['messages']) > 2:
        return END
    return REFLECT


builder = StateGraph(state_schema=MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)
builder.add_conditional_edges(GENERATE, should_continue)
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make system design using below requirement:"
                            I need a system which can handle around 100 users per min for my videos.
                        """
            )
        ]
    }
    response = graph.invoke(inputs)
    print(response)