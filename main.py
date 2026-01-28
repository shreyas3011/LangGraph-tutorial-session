import os 
from dotenv import load_dotenv

load_dotenv()



from langchain.chat_models import init_chat_model


llm=init_chat_model("llama-3.3-70b-versatile", model_provider="groq")




from typing import TypedDict
class state(TypedDict):
    messages:list


def chatbot(state:state)->state:
    return{"messages":[llm.invoke(state["messages"])]}


from langgraph.graph import StateGraph ,START,END


builder=StateGraph(state)


builder.add_node("chatbot_node",chatbot)

builder.add_edge(START,"chatbot_node")
builder.add_edge("chatbot_node",END)


graph=builder.compile()
    

message={"role":"user","content":"who step on moon first time? orint only name"}
response=graph.invoke({ "messages":[message]})
print(response["messages"][-1].content)