from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
import os

app = FastAPI()
templates = Jinja2Templates(directory="templates")

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=os.environ.get("GOOGLE_API_KEY")
)

class GoalRequest(BaseModel):
    goal: str

planner = PromptTemplate(
    input_variables=["goal"],
    template="Break this goal into step-by-step tasks:\n{goal}"
)

executor = PromptTemplate(
    input_variables=["tasks"],
    template="Execute the following tasks in detail:\n{tasks}"
)

validator = PromptTemplate(
    input_variables=["output"],
    template="Validate and improve the result:\n{output}"
)

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/run-agent")
def run_agent(req: GoalRequest):
    tasks = llm.invoke(planner.format(goal=req.goal)).content
    execution = llm.invoke(executor.format(tasks=tasks)).content
    final = llm.invoke(validator.format(output=execution)).content
    return {"result": final}
